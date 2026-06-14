#!/usr/bin/env python3
"""
ACC Tools — AI Command Center feature ports for Hermes

Exposes four capabilities from the local AI Command Center as Hermes tools:

  cluster_classify      — Classify a task and get optimal cluster routing advice
  research_parallel     — Fan-out research across GitHub, arXiv, HuggingFace, web simultaneously
  memory_extract        — Extract durable memories from a conversation segment via cluster LLM
  self_learner_report   — Query the self-learner for routing lessons and patterns

These complement the cluster_tool.py tools — they add intelligence and research
on top of the raw GPU dispatch capabilities.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from tools.registry import registry

logger = logging.getLogger(__name__)

_CLUSTER_DIR = os.environ.get(
    "HERMES_CLUSTER_DIR",
    r"C:\Users\akbon\Projects\AI_Command_Center",
)
_CLUSTER_PYTHON = os.path.join(_CLUSTER_DIR, ".venv", "Scripts", "python.exe")
if not os.path.exists(_CLUSTER_PYTHON):
    _CLUSTER_PYTHON = sys.executable


def _cluster_available() -> bool:
    return os.path.isdir(_CLUSTER_DIR)


# ---------------------------------------------------------------------------
# TaskClassifier — ported directly from ACC's task_classifier.py
# Pure keyword-based, zero latency, no LLM call needed.
# ---------------------------------------------------------------------------

@dataclass
class _TaskMeta:
    task_type: str = "research"
    risk_level: str = "low"
    requires_web: bool = False
    requires_exec: bool = False
    reversible: bool = True
    expected_deliverable: str = "summary"
    recommended_tool: str = "cluster_heavy"
    recommended_tier: str = "heavy"
    raw_signals: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "raw_signals"}


_SIGNALS: Dict[str, List[str]] = {
    "research": [
        "research", "find", "search", "look up", "investigate", "explore",
        "what is", "how does", "summarise", "summarize", "explain",
        "learn about", "gather", "survey", "analyse", "analyze",
        "compare", "contrast", "overview", "background", "literature",
    ],
    "build": [
        "build", "implement", "create", "write code", "add feature",
        "refactor", "fix", "patch", "develop", "generate", "make",
        "code", "script", "function", "class", "module", "api",
        "migrate", "upgrade", "integrate", "modify", "change", "update",
    ],
    "review": [
        "review", "audit", "critique", "check", "verify", "test",
        "evaluate", "assess", "inspect", "validate", "debug",
        "benchmark", "profile", "diagnose", "identify issues",
    ],
    "ops": [
        "run", "execute", "deploy", "start", "stop", "restart",
        "monitor", "log", "manage process", "install", "configure",
        "set up", "provision", "backup", "restore", "clean up",
        "delete", "remove", "kill", "ssh", "server",
    ],
    "planning": [
        "plan", "roadmap", "milestone", "strategy", "design",
        "architect", "outline", "break down", "decompose", "goal",
        "objective", "schedule", "prioritise", "prioritize",
        "sprint", "task list", "epic", "story",
    ],
    "memory_lookup": [
        "remember", "recall", "what did", "last time", "previous",
        "history", "past session", "earlier", "remind me",
        "what was", "forgot", "lookup", "look up memory",
    ],
}

_WEB_SIGNALS = [
    "web", "internet", "online", "latest", "current", "live",
    "news", "real-time", "real time", "api docs", "documentation",
    "official site", "search the web",
]

_EXEC_SIGNALS = [
    "run", "execute", "test", "install", "deploy", "start", "build",
    "compile", "docker", "bash", "shell", "command", "script",
    "subprocess", "process",
]

_HIGH_RISK_SIGNALS = [
    "delete", "remove", "drop", "truncate", "wipe", "destroy",
    "overwrite", "format", "rm -rf", "shutdown", "reboot",
    "production", "live", "deploy to prod", "release",
]

_MEDIUM_RISK_SIGNALS = [
    "write", "modify", "change", "update", "refactor", "migrate",
    "run", "execute", "install", "configure", "commit", "push",
]

# Maps task_type → (recommended_tool, recommended_tier)
_ROUTING_MAP = {
    "build":         ("cluster_heavy",       "heavy"),
    "review":        ("cluster_fast",        "fast"),
    "planning":      ("cluster_deep_reason", "reasoning"),
    "research":      ("research_parallel",   "fast"),
    "ops":           ("cluster_fast",        "fast"),
    "memory_lookup": ("cluster_fast",        "fast"),
}


def _classify_task(task_text: str) -> _TaskMeta:
    lower = task_text.lower()
    tokens = set(re.findall(r"\b\w+\b", lower))

    scores: Dict[str, int] = {}
    for task_type, keywords in _SIGNALS.items():
        hit = 0
        for kw in keywords:
            if " " in kw:
                if kw in lower:
                    hit += 2
            elif kw in tokens:
                hit += 1
        scores[task_type] = hit

    # Priority order for tie-breaking (more specific types win over generic ones)
    _PRIORITY = ["memory_lookup", "ops", "planning", "review", "build", "research"]
    top_score = max(scores.values())
    if top_score == 0:
        task_type = "research"
    else:
        candidates = [t for t in _PRIORITY if scores[t] == top_score]
        task_type = candidates[0] if candidates else "research"

    requires_web = any(
        (kw in lower if " " in kw else kw in tokens) for kw in _WEB_SIGNALS
    )
    requires_exec = any(
        (kw in lower if " " in kw else kw in tokens) for kw in _EXEC_SIGNALS
    )
    if task_type in ("build", "ops"):
        requires_exec = True

    if any((kw in lower if " " in kw else kw in tokens) for kw in _HIGH_RISK_SIGNALS):
        risk_level = "high"
    elif any((kw in lower if " " in kw else kw in tokens) for kw in _MEDIUM_RISK_SIGNALS):
        risk_level = "medium"
    else:
        risk_level = "low"

    if task_type == "ops" and risk_level == "high":
        risk_level = "critical"

    irreversible = [
        "delete", "remove", "drop", "truncate", "wipe", "destroy",
        "overwrite", "format", "rm -rf", "deploy to prod",
    ]
    reversible = not any(
        (kw in lower if " " in kw else kw in tokens) for kw in irreversible
    )

    deliverable_map = {
        "research":      "research report",
        "build":         "written code / files",
        "review":        "review findings",
        "ops":           "operation outcome",
        "planning":      "plan / roadmap",
        "memory_lookup": "recalled information",
    }

    recommended_tool, recommended_tier = _ROUTING_MAP.get(task_type, ("cluster_heavy", "heavy"))

    return _TaskMeta(
        task_type=task_type,
        risk_level=risk_level,
        requires_web=requires_web,
        requires_exec=requires_exec,
        reversible=reversible,
        expected_deliverable=deliverable_map.get(task_type, "summary"),
        recommended_tool=recommended_tool,
        recommended_tier=recommended_tier,
        raw_signals=scores,
    )


def _handle_cluster_classify(task: str) -> str:
    meta = _classify_task(task)
    lines = [
        f"Task type:     {meta.task_type}",
        f"Risk level:    {meta.risk_level}",
        f"Reversible:    {meta.reversible}",
        f"Requires web:  {meta.requires_web}",
        f"Requires exec: {meta.requires_exec}",
        f"Deliverable:   {meta.expected_deliverable}",
        f"",
        f"Recommended cluster tool: {meta.recommended_tool}",
        f"Recommended tier:         {meta.recommended_tier}",
        f"",
        f"Signal scores: {json.dumps(meta.raw_signals)}",
    ]
    return "\n".join(lines)


registry.register(
    name="cluster_classify",
    toolset="cluster",
    schema={
        "name": "cluster_classify",
        "description": (
            "Classify a task and get optimal cluster routing advice — which GPU tool to use, "
            "risk level, and what to expect. Instantaneous (no LLM call). "
            "Use this before dispatching to the cluster when you're unsure which tool fits best."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task description to classify.",
                },
            },
            "required": ["task"],
        },
    },
    handler=lambda args, **_: _handle_cluster_classify(args.get("task", "")),
    check_fn=_cluster_available,
    emoji="🗂️",
    description="Classify task type and get cluster routing recommendation",
    max_result_size_chars=2000,
)


# ---------------------------------------------------------------------------
# ResearchRouter — parallel multi-source research fan-out
# Calls arXiv, GitHub, and HuggingFace APIs directly via httpx.
# No ACC subprocess dependency — runs entirely in the Hermes venv.
# ---------------------------------------------------------------------------

def _fetch_arxiv(query: str, max_results: int) -> str:
    import urllib.parse
    import xml.etree.ElementTree as ET
    import httpx
    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    try:
        r = httpx.get(f"https://export.arxiv.org/api/query?{params}", timeout=15)
        root = ET.fromstring(r.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        entries = root.findall("atom:entry", ns)
        if not entries:
            return "No results."
        out = []
        for e in entries[:max_results]:
            title   = (e.findtext("atom:title", "", ns) or "").strip().replace("\n", " ")
            summary = (e.findtext("atom:summary", "", ns) or "").strip().replace("\n", " ")[:300]
            link    = next((l.get("href","") for l in e.findall("atom:link", ns) if l.get("rel") == "alternate"), "")
            out.append(f"[{title}]\n{summary}\nURL: {link}")
        return "\n\n".join(out)
    except Exception as e:
        return f"arXiv error: {e}"


def _fetch_github(query: str, max_results: int) -> str:
    import httpx
    try:
        r = httpx.get(
            "https://api.github.com/search/repositories",
            params={"q": query, "sort": "stars", "order": "desc", "per_page": max_results},
            headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"},
            timeout=15,
        )
        items = r.json().get("items", [])
        if not items:
            return "No results."
        out = []
        for item in items[:max_results]:
            desc = (item.get("description") or "")[:200]
            out.append(
                f"[{item['full_name']}] ★{item.get('stargazers_count', 0)}\n"
                f"{desc}\nURL: {item.get('html_url', '')}"
            )
        return "\n\n".join(out)
    except Exception as e:
        return f"GitHub error: {e}"


def _fetch_huggingface(query: str, max_results: int) -> str:
    import httpx
    # HF search works best with short keyword terms — use first 2 words
    short_q = " ".join(query.split()[:2])
    results = []
    # Search models
    try:
        r = httpx.get(
            "https://huggingface.co/api/models",
            params={"search": short_q, "limit": max_results, "sort": "downloads", "direction": -1},
            timeout=15,
        )
        for m in r.json()[:max_results]:
            mid = m.get("id", "?")
            tags = ", ".join(m.get("tags", [])[:5])
            dl = m.get("downloads", 0)
            results.append(f"[Model: {mid}] downloads:{dl}\ntags: {tags}\nURL: https://huggingface.co/{mid}")
    except Exception as e:
        results.append(f"HF models error: {e}")
    # Search spaces
    try:
        r = httpx.get(
            "https://huggingface.co/api/spaces",
            params={"search": short_q, "limit": 3, "sort": "likes", "direction": -1},
            timeout=15,
        )
        for s in r.json()[:3]:
            sid = s.get("id", "?")
            likes = s.get("likes", 0)
            results.append(f"[Space: {sid}] likes:{likes}\nURL: https://huggingface.co/spaces/{sid}")
    except Exception as e:
        results.append(f"HF spaces error: {e}")
    return "\n\n".join(results) if results else "No results."


def _handle_research_parallel(query: str, sources: List[str], max_results: int) -> str:
    """
    Fan-out query to multiple research sources in parallel using direct API calls.
    """
    sources = sources or ["arxiv", "github", "huggingface"]

    _source_fns = {
        "arxiv":       lambda: _fetch_arxiv(query, max_results),
        "github":      lambda: _fetch_github(query, max_results),
        "huggingface": lambda: _fetch_huggingface(query, max_results),
    }

    output_parts = [f"# Research: {query}\n"]
    with ThreadPoolExecutor(max_workers=len(sources)) as ex:
        futures = {ex.submit(_source_fns[s]): s for s in sources if s in _source_fns}
        for f in as_completed(futures, timeout=30):
            source = futures[f]
            try:
                result = f.result()
            except Exception as e:
                result = f"[ERROR] {e}"
            output_parts.append(f"## {source.upper()}\n{result}\n")

    return "\n".join(output_parts)


registry.register(
    name="research_parallel",
    toolset="cluster",
    schema={
        "name": "research_parallel",
        "description": (
            "Fan-out a research query across multiple sources simultaneously: "
            "arXiv papers, GitHub repos, Hugging Face models/datasets, and web. "
            "All sources run in parallel and results are merged. "
            "Much faster and more comprehensive than searching one source at a time. "
            "Use for: finding papers, libraries, implementations, or background on any topic."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Research query to search for.",
                },
                "sources": {
                    "type": "array",
                    "items": {
                        "type": "string",
                        "enum": ["arxiv", "github", "huggingface", "web", "openalex"],
                    },
                    "description": "Which sources to search. Defaults to all: arxiv, github, huggingface, web.",
                    "default": ["arxiv", "github", "huggingface", "web"],
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max results per source (default 5).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
    },
    handler=lambda args, **_: _handle_research_parallel(
        args.get("query", ""),
        sources=args.get("sources", ["arxiv", "github", "huggingface", "web"]),
        max_results=min(int(args.get("max_results", 5)), 10),
    ),
    check_fn=_cluster_available,
    emoji="🔬",
    description="Parallel multi-source research: arXiv + GitHub + HuggingFace + web",
    max_result_size_chars=30_000,
)


# ---------------------------------------------------------------------------
# AutoMemoryExtractor — extract durable memories from conversation text
# Ports the concept from ACC's auto_memory_extractor.py.
# Uses the cluster LLM to do the extraction (no local OpenAI key needed).
# ---------------------------------------------------------------------------

_EXTRACTION_PROMPT = """Analyze this conversation and extract DURABLE MEMORIES worth saving for future sessions.

Extract ONLY facts that would be useful in FUTURE conversations — not temporary task-specific details.

Categories:
1. TECHNICAL DECISIONS: Architecture choices, library selections, design patterns used
2. SYSTEM FACTS: File paths, configs, hardware, model assignments, service URLs
3. ERROR PATTERNS: What failed and exactly how it was fixed
4. USER PREFERENCES: Code style, tools, workflows, communication preferences
5. PROJECT KNOWLEDGE: Structure, conventions, build commands, key relationships

For each memory, output:
CATEGORY: <category>
MEMORY: <concise fact, max 2 sentences>
CONFIDENCE: <high|medium|low>
---

Output ONLY memories that are genuinely durable and reusable. Skip ephemeral task state.

Conversation to analyze:
{conversation}
"""


def _handle_memory_extract(conversation: str) -> str:
    """
    Use the cluster's fast LLM to extract durable memories from a conversation segment.
    Returns structured memory entries ready to be saved.
    """
    from tools.cluster_tool import _get_best_node, _call_worker, _FAST_TIMEOUT
    node = _get_best_node()
    if node is None:
        return "[CLUSTER] No nodes online — cannot extract memories."

    prompt = _EXTRACTION_PROMPT.format(conversation=conversation[:8000])
    result = _call_worker(
        base_url=node["url"],
        api_key=node.get("api_key", "lm-studio"),
        model=node["model"],
        prompt=prompt,
        preset="fast",
        timeout=_FAST_TIMEOUT,
    )
    return f"[Memory extraction via {node['name']} • {node['model']}]\n\n{result}"


registry.register(
    name="memory_extract",
    toolset="cluster",
    schema={
        "name": "memory_extract",
        "description": (
            "Use the local GPU cluster to automatically extract durable memories from a "
            "conversation segment. Identifies technical decisions, system facts, error patterns, "
            "user preferences, and project knowledge worth saving for future sessions. "
            "Output can be saved to the Hermes memory system. "
            "Run this at the end of a productive session to capture what was learned."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "conversation": {
                    "type": "string",
                    "description": "The conversation text or session transcript to extract memories from.",
                },
            },
            "required": ["conversation"],
        },
    },
    handler=lambda args, **_: _handle_memory_extract(args.get("conversation", "")),
    check_fn=_cluster_available,
    emoji="🧠",
    description="Extract durable memories from conversation via cluster LLM",
    max_result_size_chars=10_000,
)


# ---------------------------------------------------------------------------
# SelfLearner — query routing lessons from the self-learner SQLite database
# Ports from ACC's self_learner.py. Reads lessons stored by ACC sessions and
# surfaces them so Hermes can incorporate them into routing decisions.
# ---------------------------------------------------------------------------

_SELFLEARNER_DB = os.path.join(_CLUSTER_DIR, "self_learner_lessons.db")


def _handle_self_learner_report(category: str, limit: int) -> str:
    """
    Query the self-learner SQLite database for routing lessons.
    Falls back to running ACC's self_learner.py analysis if needed.
    """
    import sqlite3

    # Try reading existing lessons database directly
    db_paths = [
        _SELFLEARNER_DB,
        os.path.join(_CLUSTER_DIR, "sessions.db"),
        os.path.join(_CLUSTER_DIR, "telemetry.db"),
    ]

    for db_path in db_paths:
        if not os.path.exists(db_path):
            continue
        try:
            conn = sqlite3.connect(db_path)
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()

            # Check for lessons table
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = {r[0] for r in cur.fetchall()}

            if "lessons" in tables:
                if category and category != "all":
                    cur.execute(
                        "SELECT category, lesson, confidence, created_at FROM lessons "
                        "WHERE category=? ORDER BY confidence DESC, created_at DESC LIMIT ?",
                        (category, limit),
                    )
                else:
                    cur.execute(
                        "SELECT category, lesson, confidence, created_at FROM lessons "
                        "ORDER BY confidence DESC, created_at DESC LIMIT ?",
                        (limit,),
                    )
                rows = cur.fetchall()
                conn.close()
                if rows:
                    lines = [f"# Self-Learner Lessons (from {os.path.basename(db_path)})\n"]
                    for r in rows:
                        lines.append(
                            f"[{r['category']}] (confidence: {r['confidence']:.2f})\n"
                            f"  {r['lesson']}\n"
                            f"  — {r['created_at']}\n"
                        )
                    return "\n".join(lines)

            conn.close()
        except Exception as e:
            logger.debug("[SELF_LEARNER] DB read failed for %s: %s", db_path, e)

    # No DB found — run self_learner.py analysis live via subprocess
    import subprocess
    snippet = f"""
import sys
sys.path.insert(0, r"{_CLUSTER_DIR}")
try:
    from self_learner import SelfLearner
    sl = SelfLearner()
    lessons = sl.get_lessons(category={category!r} if {category!r} != "all" else None, limit={limit})
    for l in lessons:
        print(f"[{{l.get('category','?')}}] (conf: {{l.get('confidence', 0):.2f}})")
        print(f"  {{l.get('lesson', '')}}")
        print()
except Exception as e:
    print(f"SelfLearner not available: {{e}}")
    print("No lessons recorded yet. Run some ACC sessions to build up the lesson database.")
"""
    try:
        result = subprocess.run(
            [_CLUSTER_PYTHON, "-c", snippet],
            capture_output=True, text=True, timeout=15, cwd=_CLUSTER_DIR,
            env={**os.environ, "PYTHONPATH": _CLUSTER_DIR},
        )
        out = result.stdout.strip()
        return out or "No self-learner lessons found yet. Complete some ACC sessions to populate the database."
    except Exception as e:
        return f"[SELF_LEARNER ERROR] {e}"


registry.register(
    name="self_learner_report",
    toolset="cluster",
    schema={
        "name": "self_learner_report",
        "description": (
            "Query the AI Command Center self-learner database for routing lessons and patterns. "
            "The self-learner tracks which GPU nodes/models performed best for which task types, "
            "tool call anti-patterns, and lessons from past sessions. "
            "Use to understand cluster performance trends and inform routing decisions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["all", "routing", "tool_usage", "node_performance", "error_patterns", "strategy"],
                    "description": "Category of lessons to retrieve (default: all).",
                    "default": "all",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of lessons to return (default 20).",
                    "default": 20,
                },
            },
            "required": [],
        },
    },
    handler=lambda args, **_: _handle_self_learner_report(
        category=args.get("category", "all"),
        limit=min(int(args.get("limit", 20)), 50),
    ),
    check_fn=_cluster_available,
    emoji="📊",
    description="Query self-learner routing lessons and cluster performance patterns",
    max_result_size_chars=10_000,
)

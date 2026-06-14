#!/usr/bin/env python3
"""
AI Command Center Cluster Tools

Bridges Hermes to the local GPU cluster managed by AI Command Center (brain.py).
Exposes the cluster's key capabilities as Hermes tools available to every
Hermes interface: CLI, Telegram, Discord, Slack, MCP, cron, etc.

Tools exposed:
  cluster_query         — Route any task through brain.py (full agent routing)
  cluster_heavy         — Direct heavy-tier GPU generation (code, analysis)
  cluster_fast          — Direct fast-tier GPU generation (summaries, review)
  cluster_deep_reason   — Escalate to 27B reasoning tier on 5090
  cluster_parallel      — Dispatch N independent tasks across all GPU nodes
  cluster_search_code   — Search 73 indexed projects via ChromaDB + holographic
  cluster_speculative   — Run 3 competing strategies, thinker judges the best

Config: set HERMES_CLUSTER_DIR env var to your AI Command Center path,
or it defaults to C:\\Users\\akbon\\Projects\\AI_Command_Center
"""

import json
import logging
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
from typing import Any, Dict, Optional

from tools.registry import registry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_CLUSTER_DIR = os.environ.get(
    "HERMES_CLUSTER_DIR",
    r"C:\Users\akbon\Projects\AI_Command_Center",
)
_CLUSTER_PYTHON = os.path.join(_CLUSTER_DIR, ".venv", "Scripts", "python.exe")
_BRAIN_PY = os.path.join(_CLUSTER_DIR, "brain.py")

# Fallback to system python if no venv exists in cluster dir
if not os.path.exists(_CLUSTER_PYTHON):
    _CLUSTER_PYTHON = sys.executable

_DEFAULT_TIMEOUT = 600   # 10 min — heavy generation can take a while
_FAST_TIMEOUT = 120      # 2 min for fast-tier calls
_PARALLEL_TIMEOUT = 900  # 15 min for parallel fan-out


def _cluster_available() -> bool:
    """Check that brain.py and cluster dir exist."""
    return os.path.isfile(_BRAIN_PY) and os.path.isdir(_CLUSTER_DIR)


# ---------------------------------------------------------------------------
# Low-level runner: calls a tiny Python snippet inside the cluster venv
# so we can import cluster modules directly without subprocess overhead of
# spawning full brain.py for every call.
# ---------------------------------------------------------------------------

def _run_cluster_snippet(snippet: str, timeout: int = _DEFAULT_TIMEOUT) -> str:
    """
    Execute a Python snippet inside the AI Command Center directory/venv.
    The snippet must print its result to stdout.
    Returns stdout as a string, or an error message.
    """
    cmd = [_CLUSTER_PYTHON, "-c", snippet]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=_CLUSTER_DIR,
            env={**os.environ, "PYTHONPATH": _CLUSTER_DIR},
        )
        out = result.stdout.strip()
        if result.returncode != 0 and not out:
            err = result.stderr.strip()[-2000:] if result.stderr else "unknown error"
            return f"[CLUSTER ERROR] exit {result.returncode}: {err}"
        return out or "[CLUSTER] No output returned."
    except subprocess.TimeoutExpired:
        return f"[CLUSTER TIMEOUT] Task exceeded {timeout}s limit."
    except Exception as e:
        return f"[CLUSTER ERROR] {e}"


def _call_worker(base_url: str, api_key: str, model: str, prompt: str,
                 preset: str = "heavy", timeout: int = _DEFAULT_TIMEOUT) -> str:
    """
    Directly call an LM Studio node via OpenAI-compatible API.
    Returns the assistant message content.
    """
    # Call the LM Studio node directly — no subprocess needed, openai is installed
    try:
        from openai import OpenAI
        import sys
        sys.path.insert(0, _CLUSTER_DIR)
        import config as _cc  # type: ignore
        presets = {
            "heavy":     dict(max_tokens=_cc.HEAVY_MAX_TOKENS,     temperature=_cc.HEAVY_TEMPERATURE,     top_p=_cc.HEAVY_TOP_P,     system=_cc.HEAVY_SYSTEM_MSG),
            "fast":      dict(max_tokens=_cc.FAST_MAX_TOKENS,      temperature=_cc.FAST_TEMPERATURE,      top_p=_cc.FAST_TOP_P,      system=_cc.FAST_SYSTEM_MSG),
            "reasoning": dict(max_tokens=_cc.REASONING_MAX_TOKENS, temperature=_cc.REASONING_TEMPERATURE, top_p=_cc.REASONING_TOP_P, system=_cc.REASONING_SYSTEM_MSG),
        }
        p = presets.get(preset, presets["heavy"])
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": p["system"]},
                {"role": "user", "content": prompt},
            ],
            max_tokens=p["max_tokens"],
            temperature=p["temperature"],
            top_p=p["top_p"],
        )
        msg = resp.choices[0].message
        content = msg.content or ""
        # Thinking models (Qwen3, Gemma with thinking) put actual answer in
        # reasoning_content when content is empty — extract the final answer.
        if not content.strip():
            rc = getattr(msg, "reasoning_content", "") or ""
            if rc:
                import re
                # reasoning_content may be JSON with a final answer key
                m = re.search(r'"([^"]{10,}?)"\s*\}?\s*$', rc, re.DOTALL)
                content = m.group(1) if m else rc.split("\n")[-1].strip()
        return content or "[CLUSTER] Model returned empty response."
    except Exception as e:
        return f"[CLUSTER ERROR] {e}"


# ---------------------------------------------------------------------------
# Live node discovery — probes every configured node at call time,
# caches results for _DISCOVERY_TTL seconds so back-to-back calls are fast.
# ---------------------------------------------------------------------------

_DISCOVERY_TTL = 30.0          # seconds before re-probing nodes
_discovery_lock = threading.Lock()
_discovery_cache: Dict[str, Any] = {"ts": 0.0, "nodes": []}  # {"ts": float, "nodes": [...]}

# Static node list read directly from AI Command Center config
_STATIC_NODES = [
    {"name": "5090+3050", "gpu": "RTX 5090 32GB + RTX 3050", "base_url": "http://192.168.50.150:1234", "api_key": "lm-studio"},
    {"name": "A2000",     "gpu": "RTX A2000",                 "base_url": "http://192.168.50.4:1234",   "api_key": "lm-studio"},
    {"name": "4070",      "gpu": "RTX 4070",                  "base_url": "http://192.168.50.3:1234",   "api_key": "lm-studio"},
    {"name": "Xeon",      "gpu": "2x RTX 3060 + Xeon",        "base_url": "http://192.168.50.167:1234", "api_key": "lm-studio"},
    {"name": "M620",      "gpu": "Dell M620 (Quadro M620)",   "base_url": "http://192.168.50.141:1234", "api_key": "lm-studio"},
]


def _probe_node(node: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Probe a single LM Studio node. Returns enriched node dict if online,
    None if unreachable. Queries /v1/models to get the actually-loaded model.
    """
    import httpx
    base = node["base_url"]
    try:
        resp = httpx.get(
            f"{base}/v1/models",
            headers={"Authorization": f"Bearer {node['api_key']}"},
            timeout=4.0,
        )
        data = resp.json().get("data", [])
        if not data:
            return None
        model_id = data[0].get("id", "unknown")
        return {
            "name": node["name"],
            "gpu":  node["gpu"],
            "url":  f"{base}/v1",
            "api_key": node["api_key"],
            "model": model_id,
        }
    except Exception:
        return None


def _get_live_nodes(force: bool = False) -> list:
    """
    Return list of currently-online nodes, probing in parallel.
    Results are cached for _DISCOVERY_TTL seconds.
    Pass force=True to bypass cache (e.g. at the start of cluster_query).
    """
    import time
    now = time.monotonic()
    with _discovery_lock:
        if not force and (now - _discovery_cache["ts"]) < _DISCOVERY_TTL:
            return _discovery_cache["nodes"]

    # Probe all nodes in parallel (4s timeout each, non-blocking outside lock)
    online = []
    with ThreadPoolExecutor(max_workers=len(_STATIC_NODES)) as ex:
        futures = {ex.submit(_probe_node, n): n for n in _STATIC_NODES}
        for f in as_completed(futures, timeout=6):
            result = f.result()
            if result:
                online.append(result)

    # Sort: put 5090 first (primary brain), then others by name
    online.sort(key=lambda n: (0 if n["name"] == "5090+3050" else 1, n["name"]))

    with _discovery_lock:
        _discovery_cache["ts"] = time.monotonic()
        _discovery_cache["nodes"] = online

    names = [f"{n['name']}({n['model']})" for n in online]
    logger.info("[CLUSTER] %d node(s) online: %s", len(online), ", ".join(names))
    return online


def _get_best_node(prefer: str = "any") -> Optional[Dict[str, Any]]:
    """Return the first online node, optionally preferring the 5090 for reasoning."""
    nodes = _get_live_nodes()
    if not nodes:
        return None
    if prefer == "brain":
        for n in nodes:
            if n["name"] == "5090+3050":
                return n
    return nodes[0]


# ---------------------------------------------------------------------------
# TOOL: cluster_query — full brain.py routing
# ---------------------------------------------------------------------------

def _handle_cluster_query(task: str, timeout: int = _DEFAULT_TIMEOUT) -> str:
    """
    Route a task through brain.py's full agent router. Falls back to direct
    heavy-tier call if brain.py can't be imported (e.g. missing optional deps).
    """
    snippet = f"""
import sys
sys.path.insert(0, r"{_CLUSTER_DIR}")
try:
    from brain import run_one_shot
    result = run_one_shot({task!r})
    print(result)
except Exception as e:
    # brain.py unavailable — fall back to direct cluster call
    import os
    from openai import OpenAI
    import config as _cc
    node_url = _cc.HEAVY_SERVER if hasattr(_cc, 'HEAVY_SERVER') else _cc.NODES[0]['url']
    api_key  = _cc.HEAVY_API_KEY if hasattr(_cc, 'HEAVY_API_KEY') else 'lm-studio'
    model    = _cc.HEAVY_MODEL_ID if hasattr(_cc, 'HEAVY_MODEL_ID') else _cc.BRAIN_MODEL_ID
    client = OpenAI(base_url=node_url, api_key=api_key, timeout={timeout})
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {{"role": "system", "content": _cc.HEAVY_SYSTEM_MSG}},
            {{"role": "user",   "content": {task!r}}},
        ],
        max_tokens=_cc.HEAVY_MAX_TOKENS,
        temperature=_cc.HEAVY_TEMPERATURE,
    )
    print(resp.choices[0].message.content or '')
"""
    return _run_cluster_snippet(snippet, timeout=timeout)


registry.register(
    name="cluster_query",
    toolset="cluster",
    schema={
        "name": "cluster_query",
        "description": (
            "Route any complex task through the local GPU cluster via AI Command Center. "
            "The cluster's router automatically picks the best specialized agent "
            "(CodeAgent on A2000, ResearchAgent, PlannerAgent on 5090 reasoning tier). "
            "Use for: complex code generation, deep research, architectural planning, "
            "anything that benefits from local GPU inference instead of cloud APIs. "
            "Runs on your local RTX 5090, A2000, Xeon 3060, and M620 nodes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Detailed description of the task for the cluster to execute.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Max seconds to wait (default 600). Use 900 for very large codegen tasks.",
                    "default": 600,
                },
            },
            "required": ["task"],
        },
    },
    handler=lambda args, **_: _handle_cluster_query(
        args.get("task", ""),
        timeout=int(args.get("timeout", _DEFAULT_TIMEOUT)),
    ),
    check_fn=_cluster_available,
    emoji="🖥️",
    description="Route tasks to local GPU cluster (AI Command Center)",
    max_result_size_chars=50_000,
)


# ---------------------------------------------------------------------------
# TOOL: cluster_heavy — direct heavy-tier GPU generation
# ---------------------------------------------------------------------------

def _handle_cluster_heavy(task: str) -> str:
    node = _get_best_node()
    if node is None:
        return "[CLUSTER] No nodes online. Start LM Studio on at least one cluster machine."
    logger.info("[CLUSTER HEAVY] Routing to %s (%s) -> %s", node["name"], node["gpu"], node["model"])
    return _call_worker(
        base_url=node["url"],
        api_key=node.get("api_key", "lm-studio"),
        model=node["model"],
        prompt=task,
        preset="heavy",
        timeout=_DEFAULT_TIMEOUT,
    )


registry.register(
    name="cluster_heavy",
    toolset="cluster",
    schema={
        "name": "cluster_heavy",
        "description": (
            "Send a task directly to the best heavy-tier GPU in the cluster "
            "(Qwen3.5-35B, CodeStral-22B, Nemotron-120B, Gemma-4-26B). "
            "Best for: writing full programs, complex refactors, code generation, "
            "large context analysis. Auto-selects the best available heavy node."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The coding or analysis task to send to the heavy GPU worker.",
                },
            },
            "required": ["task"],
        },
    },
    handler=lambda args, **_: _handle_cluster_heavy(args.get("task", "")),
    check_fn=_cluster_available,
    emoji="⚡",
    description="Direct heavy-tier GPU generation on cluster",
    max_result_size_chars=50_000,
)


# ---------------------------------------------------------------------------
# TOOL: cluster_fast — direct fast-tier GPU generation
# ---------------------------------------------------------------------------

def _handle_cluster_fast(task: str) -> str:
    node = _get_best_node()
    if node is None:
        return "[CLUSTER] No nodes online. Start LM Studio on at least one cluster machine."
    logger.info("[CLUSTER FAST] Routing to %s -> %s", node["name"], node["model"])
    return _call_worker(
        base_url=node["url"],
        api_key=node.get("api_key", "lm-studio"),
        model=node["model"],
        prompt=task,
        preset="fast",
        timeout=_FAST_TIMEOUT,
    )


registry.register(
    name="cluster_fast",
    toolset="cluster",
    schema={
        "name": "cluster_fast",
        "description": (
            "Send a quick task to the best fast-tier GPU in the cluster "
            "(Qwen3.5-9B, Phi-4-mini, Qwen2.5-0.5B, Mistral-3B). "
            "Best for: code review, summaries, explanations, docstrings, "
            "small edits, quick Q&A. Much faster than heavy tier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The quick task to send to the fast GPU worker.",
                },
            },
            "required": ["task"],
        },
    },
    handler=lambda args, **_: _handle_cluster_fast(args.get("task", "")),
    check_fn=_cluster_available,
    emoji="⚡",
    description="Direct fast-tier GPU generation on cluster",
    max_result_size_chars=20_000,
)


# ---------------------------------------------------------------------------
# TOOL: cluster_deep_reason — 27B reasoning tier on 5090
# ---------------------------------------------------------------------------

def _handle_cluster_deep_reason(problem: str) -> str:
    # Prefer the 5090 (brain node) for reasoning; fall back to any online node
    node = _get_best_node(prefer="brain")
    if node is None:
        return "[CLUSTER] No nodes online. Start LM Studio on at least one cluster machine."
    logger.info("[CLUSTER DEEP REASON] Routing to %s -> %s", node["name"], node["model"])
    sys.path.insert(0, _CLUSTER_DIR)
    try:
        import config as _cc  # type: ignore
        system = _cc.REASONING_SYSTEM_MSG
        max_tokens = _cc.REASONING_MAX_TOKENS
        temperature = _cc.REASONING_TEMPERATURE
        top_p = _cc.REASONING_TOP_P
    except Exception:
        system = "You are a deep reasoning AI. Think carefully and thoroughly."
        max_tokens = 8192
        temperature = 0.2
        top_p = 0.95
    return _call_worker(
        base_url=node["url"],
        api_key=node.get("api_key", "lm-studio"),
        model=node["model"],
        prompt=problem,
        preset="reasoning",
        timeout=_DEFAULT_TIMEOUT,
    )


registry.register(
    name="cluster_deep_reason",
    toolset="cluster",
    schema={
        "name": "cluster_deep_reason",
        "description": (
            "Escalate a hard problem to the 27B distilled reasoning model on the RTX 5090. "
            "This is the cluster's dedicated thinking tier — tuned for architectural decisions, "
            "complex debugging, multi-step planning, and problems that need extended reasoning. "
            "Slower but significantly more thorough than heavy or fast tier."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "problem": {
                    "type": "string",
                    "description": "The complex problem, architectural question, or planning task requiring deep reasoning.",
                },
            },
            "required": ["problem"],
        },
    },
    handler=lambda args, **_: _handle_cluster_deep_reason(args.get("problem", "")),
    check_fn=_cluster_available,
    emoji="🧠",
    description="27B reasoning tier on RTX 5090 for hard problems",
    max_result_size_chars=50_000,
)


# ---------------------------------------------------------------------------
# TOOL: cluster_parallel — dispatch N tasks across all GPU nodes simultaneously
# ---------------------------------------------------------------------------

def _handle_cluster_parallel(tasks: list, tier: str = "heavy") -> str:
    """
    Discover online nodes first, then dispatch one task per node simultaneously.
    If tasks > nodes, cycles through nodes. If only 1 node is up, all tasks go there.
    """
    try:
        from openai import OpenAI

        # Live probe — always force-refresh for parallel so we know exactly what's up
        live_nodes = _get_live_nodes(force=True)
        if not live_nodes:
            return "[CLUSTER] No nodes online. Start LM Studio on at least one cluster machine."

        n_nodes = len(live_nodes)
        logger.info("[CLUSTER PARALLEL] %d node(s) online, %d task(s)", n_nodes, len(tasks))

        sys.path.insert(0, _CLUSTER_DIR)
        try:
            import config as _cc  # type: ignore
            presets = {
                "heavy": dict(max_tokens=_cc.HEAVY_MAX_TOKENS, temperature=_cc.HEAVY_TEMPERATURE, top_p=_cc.HEAVY_TOP_P, system=_cc.HEAVY_SYSTEM_MSG),
                "fast":  dict(max_tokens=_cc.FAST_MAX_TOKENS,  temperature=_cc.FAST_TEMPERATURE,  top_p=_cc.FAST_TOP_P,  system=_cc.FAST_SYSTEM_MSG),
            }
        except Exception:
            presets = {
                "heavy": dict(max_tokens=8192, temperature=0.3, top_p=0.95, system="You are an expert coder. Write clean, production-ready code."),
                "fast":  dict(max_tokens=4096, temperature=0.1, top_p=0.9,  system="You are a fast, concise assistant. Give direct, accurate answers."),
            }
        p = presets.get(tier, presets["heavy"])

        def run_on_node(i: int, task_text: str, node: dict) -> tuple:
            try:
                client = OpenAI(base_url=node["url"], api_key=node.get("api_key", "lm-studio"), timeout=_PARALLEL_TIMEOUT)
                resp = client.chat.completions.create(
                    model=node["model"],
                    messages=[{"role": "system", "content": p["system"]}, {"role": "user", "content": task_text}],
                    max_tokens=p["max_tokens"],
                    temperature=p["temperature"],
                    top_p=p["top_p"],
                )
                msg = resp.choices[0].message
                content = msg.content or getattr(msg, "reasoning_content", "") or ""
                return i, node["name"], content or "[empty response]"
            except Exception as e:
                return i, node["name"], f"[ERROR] {e}"

        # Assign tasks to nodes — cycle through available nodes
        assignments = [(i, task, live_nodes[i % n_nodes]) for i, task in enumerate(tasks)]
        max_workers = min(len(assignments), 8)

        results = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(run_on_node, i, t, n): i for i, t, n in assignments}
            for f in as_completed(futures, timeout=_PARALLEL_TIMEOUT):
                i, node_name, res = f.result()
                results[i] = (node_name, res)

        output_parts = [f"[{n_nodes} node(s) online: {', '.join(n['name'] for n in live_nodes)}]\n"]
        for i, (task, result) in enumerate(zip(tasks, results)):
            node_name, res = result or ("?", "[NO RESULT]")
            output_parts.append(f"--- Task {i+1} [{node_name}]: {task[:80]} ---\n{res}\n")
        return "\n".join(output_parts)

    except Exception as e:
        return f"[CLUSTER PARALLEL ERROR] {e}"


registry.register(
    name="cluster_parallel",
    toolset="cluster",
    schema={
        "name": "cluster_parallel",
        "description": (
            "Dispatch multiple independent tasks across ALL GPU nodes simultaneously. "
            "Tasks run in parallel — 4 workers max, one per cluster node. "
            "Best for: generating multiple code modules at once, research fan-out, "
            "running the same prompt across different models, batch analysis. "
            "Returns all results aggregated. Much faster than running tasks sequentially."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of independent task descriptions to dispatch in parallel (max 4).",
                },
                "tier": {
                    "type": "string",
                    "enum": ["heavy", "fast"],
                    "description": "Which GPU tier to use: 'heavy' for large models, 'fast' for quick tasks.",
                    "default": "heavy",
                },
            },
            "required": ["tasks"],
        },
    },
    handler=lambda args, **_: _handle_cluster_parallel(
        args.get("tasks", []),
        tier=args.get("tier", "heavy"),
    ),
    check_fn=_cluster_available,
    emoji="⚡",
    description="Parallel GPU fan-out across all cluster nodes",
    max_result_size_chars=100_000,
)


# ---------------------------------------------------------------------------
# TOOL: cluster_search_code — ChromaDB + holographic codebase search
# ---------------------------------------------------------------------------

def _handle_cluster_search_code(query: str, n_results: int = 10) -> str:
    snippet = f"""
import sys, json
sys.path.insert(0, r"{_CLUSTER_DIR}")

try:
    from tools.memory import search_holographic, search_my_codebase
    results = search_holographic({query!r}, n_results={n_results})
    if not results or "no results" in str(results).lower():
        results = search_my_codebase({query!r}, n_results={n_results})
    print(results)
except Exception as e:
    # Fallback: direct ChromaDB query
    import chromadb
    import config
    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    col = client.get_collection(config.CHROMA_COLLECTION)
    res = col.query(query_texts=[{query!r}], n_results={n_results})
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    for doc, meta in zip(docs, metas):
        print(f"[{{meta.get('source','?')}}]")
        print(doc[:500])
        print()
"""
    return _run_cluster_snippet(snippet, timeout=30)


registry.register(
    name="cluster_search_code",
    toolset="cluster",
    schema={
        "name": "cluster_search_code",
        "description": (
            "Search across 73 indexed local projects using the cluster's ChromaDB + "
            "holographic 10000D Fourier memory. Finds semantically similar code, "
            "functions, patterns, and documentation across your entire codebase. "
            "Much more powerful than grep — understands meaning not just keywords."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description of what to find in the codebase.",
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 10, max 25).",
                    "default": 10,
                },
            },
            "required": ["query"],
        },
    },
    handler=lambda args, **_: _handle_cluster_search_code(
        args.get("query", ""),
        n_results=min(int(args.get("n_results", 10)), 25),
    ),
    check_fn=_cluster_available,
    emoji="🔍",
    description="Semantic codebase search via ChromaDB + holographic memory",
    max_result_size_chars=30_000,
)


# ---------------------------------------------------------------------------
# TOOL: cluster_speculative — 3 competing strategies, thinker judges best
# ---------------------------------------------------------------------------

def _handle_cluster_speculative(task: str, context: str = "") -> str:
    full_task = f"{context}\n\n{task}".strip() if context else task
    snippet = f"""
import sys, json
sys.path.insert(0, r"{_CLUSTER_DIR}")

try:
    from tools.workers import SpeculativeBranch
    sb = SpeculativeBranch()
    result = sb.call(json.dumps({{"task_description": {full_task!r}}}))
    print(result)
except Exception:
    # Fallback: manual 3-branch parallel with thinker judgment
    import config, cluster
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from openai import OpenAI

    task = {full_task!r}

    # Phase 1: generate 3 strategy prompts
    thinker = OpenAI(base_url=config.REASONING_SERVER, api_key=config.REASONING_API_KEY)
    plan_resp = thinker.chat.completions.create(
        model=config.REASONING_MODEL_ID,
        messages=[
            {{"role": "system", "content": "You are a planning AI. Output exactly 3 numbered strategies (one per line) for solving the task. Be concise, one sentence each."}},
            {{"role": "user", "content": f"Task: {{task}}\\n\\nGive 3 distinct approaches to solve this."}},
        ],
        max_tokens=config.SPECULATIVE_THINKER_TOKENS,
        temperature=0.7,
    )
    strategies_text = plan_resp.choices[0].message.content
    strategies = [s.strip() for s in strategies_text.split("\\n") if s.strip() and s.strip()[0].isdigit()][:3]

    # Phase 2: run each strategy on a different node in parallel
    def run_branch(i, strategy):
        node, err = cluster.get_best_node("heavy")
        if not node:
            return i, strategy, f"[NO NODE] {{err}}"
        prompt = f"Task: {{task}}\\n\\nApproach: {{strategy}}\\n\\nImplement this approach fully."
        result = cluster.call_worker(node, prompt, preset="heavy")
        return i, strategy, result

    branch_results = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futures = [ex.submit(run_branch, i, s) for i, s in enumerate(strategies)]
        for f in as_completed(futures, timeout=config.SPECULATIVE_BRANCH_TIMEOUT):
            branch_results.append(f.result())
    branch_results.sort(key=lambda x: x[0])

    # Phase 3: thinker judges the best result
    branches_summary = "\\n\\n".join(
        f"=== Branch {{i+1}}: {{strategy}} ===\\n{{result[:2000]}}"
        for i, strategy, result in branch_results
    )
    judge_resp = thinker.chat.completions.create(
        model=config.REASONING_MODEL_ID,
        messages=[
            {{"role": "system", "content": "You are a senior engineer judging competing implementations. Pick the best one and explain why. Then output the winning implementation in full."}},
            {{"role": "user", "content": f"Task: {{task}}\\n\\nThree competing implementations:\\n{{branches_summary}}\\n\\nJudge and output the best implementation."}},
        ],
        max_tokens=config.SPECULATIVE_JUDGE_TOKENS,
        temperature=0.2,
    )
    print(judge_resp.choices[0].message.content)
"""
    return _run_cluster_snippet(snippet, timeout=_PARALLEL_TIMEOUT)


registry.register(
    name="cluster_speculative",
    toolset="cluster",
    schema={
        "name": "cluster_speculative",
        "description": (
            "Run speculative parallel branching: the 27B reasoning model proposes 3 competing "
            "strategies, all 3 run simultaneously on different GPU nodes, then the thinker "
            "judges and outputs the best result. Use when you want the highest quality answer "
            "and have time for it — architectural decisions, algorithm design, hard bugs. "
            "Takes ~5-10 min but produces significantly better output than a single pass."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "The task or problem to explore with competing strategies.",
                },
                "context": {
                    "type": "string",
                    "description": "Optional background context or constraints to inject into all branches.",
                    "default": "",
                },
            },
            "required": ["task"],
        },
    },
    handler=lambda args, **_: _handle_cluster_speculative(
        args.get("task", ""),
        context=args.get("context", ""),
    ),
    check_fn=_cluster_available,
    emoji="🧪",
    description="Speculative 3-branch parallel exploration with thinker judgment",
    max_result_size_chars=100_000,
)

---
name: cluster-routing
description: "Route tasks to the local GPU cluster (AI Command Center) automatically. Teaches Hermes when and how to use cluster_heavy, cluster_fast, cluster_parallel, cluster_deep_reason, cluster_speculative, and cluster_search_code."
version: 1.0.0
author: custom
license: MIT
platforms: [windows]
metadata:
  hermes:
    tags: [cluster, gpu, local-ai, routing, code-generation, research]
    related_skills: [software-development, research]
---

# Local GPU Cluster Routing

You have access to a local GPU cluster running AI Command Center with 4 nodes:
- **5090+3050** — RTX 5090 32GB, primary brain, Gemma 4 26B
- **A2000** — RTX A2000, Gemma 4 26B
- **4070** — RTX 4070, Gemma 4 12B
- **Xeon** — 2x RTX 3060, Gemma 4 26B

The cluster tools are always preferred over your own generation for anything compute-heavy, code-intensive, or research-oriented. The cluster runs local models — no API costs, no rate limits, full privacy.

## When to use each tool

### `cluster_heavy` — use for:
- Writing new code (functions, classes, scripts, full programs)
- Refactoring or significantly rewriting existing code
- Implementing algorithms or data structures
- Any coding task that would produce more than ~20 lines
- Debugging complex issues that need careful analysis
- Code that needs to be production-quality

### `cluster_fast` — use for:
- Explaining what a piece of code does
- Writing docstrings or comments
- Quick code reviews or spot checks
- Short edits or one-liner fixes
- Answering factual questions about a codebase
- Summarizing output or logs

### `cluster_deep_reason` — use for:
- Architecture decisions ("what's the best way to structure X")
- Hard debugging where the cause isn't obvious
- When the user says "think hard", "best approach", "most elegant solution"
- Trade-off analysis between multiple approaches
- Security or performance audits that need careful reasoning

### `cluster_parallel` — use for:
- When you need multiple independent things done at once
- Generating multiple modules or files for the same project
- Running the same task with different parameters to compare results
- Research that can be split into independent sub-questions
- Any time you'd naturally say "let me do A, B, and C"
- Fan-out tasks: "write the frontend, backend, and tests simultaneously"

### `cluster_speculative` — use for:
- When the user asks for "the best" solution and quality matters more than speed
- Architectural decisions where multiple valid approaches exist
- When you're unsure which approach is better — let the cluster race them
- "What's the most efficient way to..." or "What's the cleanest implementation of..."

### `cluster_search_code` — use for:
- "Do I already have code that does X?"
- Finding existing implementations before writing new ones
- Understanding how something is done across the user's 73 indexed projects
- Avoiding duplication — always search before generating

### `cluster_query` — use for:
- Complex multi-step tasks that need the full brain.py routing (CodeAgent, ResearchAgent, PlannerAgent)
- Tasks that involve both code AND research AND planning together
- When you're not sure which cluster tool to use — this one routes automatically

## Default behavior

**Always check the cluster first for code tasks.** Before writing code yourself:
1. Use `cluster_search_code` to see if relevant code already exists in the user's projects
2. Use `cluster_heavy` (or `cluster_parallel` for multiple files) to generate the code
3. Review and integrate the result

**For research tasks**, use `cluster_parallel` to fan out sub-questions across nodes simultaneously rather than answering them sequentially yourself.

**For single-node tasks** (only one node online), all cluster tools still work — they route to whatever is available.

## How to present cluster results

- Prefix the response with which node(s) handled it: `[5090+3050 • Gemma 4 26B]`
- If parallel, show which node handled which task
- Don't hide that the cluster was used — the user wants to know their hardware is working

## When NOT to use the cluster

- Simple factual questions you can answer directly ("what does `len()` do")
- Conversational responses
- Tasks that need real-time web search (use `web_search` instead)
- File reads, writes, terminal commands — handle those yourself with your own tools

## Workflow example

User: "Write me a REST API for managing a task list"

Good workflow:
1. `cluster_search_code` — search for any existing task/API code in their projects
2. `cluster_parallel` — dispatch ["write the FastAPI routes", "write the data models", "write the tests"] to 3 nodes simultaneously
3. Integrate the results and present them

Bad workflow: write the whole API yourself without touching the cluster.

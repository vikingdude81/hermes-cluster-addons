# hermes-cluster-addons

Custom add-ons for [Hermes Agent](https://github.com/NousResearch/hermes-agent) that integrate a local GPU cluster and holographic RAG memory system.

Built on top of [AI Command Center](https://github.com/vikingdude81/AI_Command_Center) — a local GPU node orchestrator running LM Studio across multiple machines on LAN.

---

## What's included

| Package | Files | What it adds |
|---|---|---|
| **Cluster Tools** | `tools/cluster_tool.py` + `tools/acc_tools.py` | 11 tools to dispatch tasks to local GPU nodes |
| **FTTF Memory** | `plugins/memory/holographic/` | Holographic Fourier RAG as Layer 2 memory |
| **Cluster Routing Skill** | `skills/cluster-routing/skill.md` | Always-active prompt teaching Hermes when to use the cluster |

---

## Package 1: Cluster Tools (11 tools)

Bridges Hermes to a local [LM Studio](https://lmstudio.ai) GPU cluster over LAN. Tools are available on every Hermes interface — CLI, Telegram, Discord, MCP, cron — automatically.

### Features
- **Live node discovery** — probes all configured nodes in parallel at startup (4s timeout, 30s cache). Only routes to nodes that are actually online.
- **Automatic model detection** — queries `/v1/models` on each node so it always uses whatever model is actually loaded, no hardcoding.
- **Graceful degradation** — if all nodes are offline, tools return a clear error. If only one node is up, all tools route to it.
- **Thinking model support** — handles models that return answers in `reasoning_content` instead of `content`.

### Tools from `cluster_tool.py`

| Tool | Use for |
|---|---|
| `cluster_query` | Complex multi-step tasks — brain.py picks the right specialized agent automatically |
| `cluster_heavy` | Writing full programs, large refactors, 20+ line code generation |
| `cluster_fast` | Code review, summaries, docstrings, quick Q&A (2 min timeout) |
| `cluster_deep_reason` | Architecture decisions, hard debugging, multi-step planning (routes to primary brain node) |
| `cluster_parallel` | Multiple independent tasks simultaneously — one per online node |
| `cluster_search_code` | Semantic search across your indexed codebase via ChromaDB |
| `cluster_speculative` | 3 competing strategies in parallel, thinker judges the best — highest quality output |

### Tools from `acc_tools.py`

| Tool | Use for |
|---|---|
| `cluster_classify` | Instant task type + risk level + routing recommendation (no LLM call) |
| `research_parallel` | arXiv + GitHub + HuggingFace + web all at once, results merged |
| `memory_extract` | Extract durable memories from a conversation segment via cluster LLM |
| `self_learner_report` | Query which nodes/models performed best for which task types |

### Node configuration

Edit `_STATIC_NODES` in `cluster_tool.py` to match your LAN:

```python
_STATIC_NODES = [
    {"name": "5090",  "gpu": "RTX 5090 32GB", "base_url": "http://192.168.1.10:1234", "api_key": "lm-studio"},
    {"name": "A2000", "gpu": "RTX A2000",      "base_url": "http://192.168.1.11:1234", "api_key": "lm-studio"},
    # add more nodes here
]
```

### Installation

1. Copy `tools/cluster_tool.py` and `tools/acc_tools.py` into your Hermes `tools/` directory.

2. Add the `cluster` toolset to `toolsets.py` — paste the contents of `toolsets_snippet.py` into the `TOOLSETS` dict.

3. Enable the cluster toolset in `$HERMES_HOME/config.yaml`:
   ```yaml
   platform_toolsets:
     cli: [shell, files, web, cluster]
     telegram: [shell, files, web, cluster]
   ```

4. Set the path to your AI Command Center (if not at the default):
   ```bash
   export HERMES_CLUSTER_DIR=/path/to/AI_Command_Center
   ```

5. Install required Python packages in the Hermes venv:
   ```bash
   uv pip install openai httpx
   ```

### Requirements

- Python 3.11+
- `openai` and `httpx` packages in the Hermes venv
- LM Studio running on at least one LAN node
- (Optional) [AI Command Center](https://github.com/vikingdude81/AI_Command_Center) for `cluster_query` and `cluster_search_code`

---

## Package 2: FTTF Holographic RAG Memory

Integrates [FTTF Holographic RAG](https://github.com/vikingdude81/FTTF-Holographic-RAG) as a second memory layer inside the existing `hermes-memory-store` plugin.

### Architecture

```
hermes-memory-store plugin
├── Layer 1: SQLite fact store (original plugin)
│     Structured facts with trust scoring and entity resolution
└── Layer 2: FTTF Holographic RAG  ← added by this package
      10000D Fourier HRR + BM25 over ChromaDB
      Auto-prefetch: injects relevant code context before every turn
```

### Tools added

| Tool | Description |
|---|---|
| `holo_search` | Vector semantic search across all indexed projects |
| `holo_keyword_search` | BM25 exact-match — great for identifiers and error messages |
| `holo_hybrid_search` | Fused vector + keyword with configurable alpha blend |
| `holo_search_scoped` | Search within one specific project |
| `holo_list_projects` | List all indexed projects in ChromaDB |

### Key design decisions

- **Non-blocking init** — initializes ChromaDB in a background thread; Hermes starts instantly even with 24K+ indexed docs.
- **Graceful Ollama degradation** — if Ollama is unreachable, vector/hybrid search silently returns empty. BM25 keyword search still works without Ollama.
- **Additive** — runs alongside the original SQLite fact store, doesn't replace it. Both layers contribute to prefetch context.
- **Batched queries** — ChromaDB is queried in 500-doc batches to avoid SQLite's variable limit (required for collections >999 docs).

### Installation

1. Install FTTF Holographic RAG into the Hermes venv:
   ```bash
   uv pip install -e /path/to/FTTF-Holographic-RAG
   ```

2. Apply the upstream patches to `fttf_holo_rag` (fixes SQLite variable limit bug):
   ```bash
   cd /path/to/FTTF-Holographic-RAG
   patch -p1 < /path/to/hermes-cluster-addons/patches/fttf_keyword_batching.patch
   patch -p1 < /path/to/hermes-cluster-addons/patches/fttf_list_projects_batching.patch
   ```

3. Copy the plugin files into your Hermes installation:
   ```
   plugins/memory/holographic/fttf_layer.py    → hermes-agent/plugins/memory/holographic/
   plugins/memory/holographic/__init__.py       → hermes-agent/plugins/memory/holographic/  (replaces existing)
   ```

4. Start Ollama with the embedding model:
   ```bash
   ollama pull nomic-embed-text
   ollama serve
   ```

5. Configure in `$HERMES_HOME/config.yaml` (see `config/config_example.yaml`).

### Requirements

- `fttf_holo_rag` package (editable install)
- `chromadb` package
- Ollama running with `nomic-embed-text` (for vector/hybrid search)
- A pre-built ChromaDB collection (ingest your codebase first)

---

## Package 3: Cluster Routing Skill

An always-active Hermes skill that teaches the LLM when and how to use each cluster tool — making cluster-first routing the default for code and research tasks.

### Installation

```bash
mkdir -p ~/.hermes/skills/cluster-routing
cp skills/cluster-routing/skill.md ~/.hermes/skills/cluster-routing/skill.md
```

Add to `$HERMES_HOME/config.yaml`:
```yaml
skills:
  always_active: [cluster-routing]
```

---

## Upstream patches

Two bugs were found and fixed in `fttf_holo_rag` during development. Patches are in `patches/` and should be submitted to the upstream repo:

- **`fttf_keyword_batching.patch`** — `build_from_chromadb()` now fetches in 500-doc batches instead of one large query. Fixes `too many SQL variables` on collections with >999 documents.
- **`fttf_list_projects_batching.patch`** — `list_projects()` same fix — paginates metadata scan across all batches.

---

## Roadmap

- [ ] AutoCompact port — smarter context compression with circuit breaker
- [ ] PolicyEngine — per-task-type research budget enforcement
- [ ] CostTracker — token usage dashboard across cluster nodes
- [ ] SessionTelemetry — per-session event log (LLM calls, tool calls, routing decisions)
- [ ] Ingest tool — add files/projects to ChromaDB from within Hermes
- [ ] Split into separate pip-installable packages with `hermes-plugin` entry points

---

## License

MIT

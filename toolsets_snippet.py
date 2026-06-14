# Add this "cluster" entry to your Hermes toolsets.py TOOLSETS dict.
# Place it anywhere before the closing brace of TOOLSETS = { ... }

    "cluster": {
        "description": (
            "Local GPU cluster tools via AI Command Center. "
            "Route tasks to RTX 5090, A2000, 4070, Xeon nodes running "
            "Gemma, Qwen, or any LM Studio model locally. "
            "Includes: full brain routing, heavy/fast tier generation, "
            "27B deep reasoning, parallel fan-out, semantic codebase search, "
            "speculative 3-branch exploration, task classification, "
            "multi-source research, memory extraction, and self-learner reporting."
        ),
        "tools": [
            # cluster_tool.py
            "cluster_query",        # Full brain.py routing (CodeAgent/ResearchAgent/PlannerAgent)
            "cluster_heavy",        # Direct heavy-tier GPU (large code generation)
            "cluster_fast",         # Direct fast-tier GPU (quick tasks, review)
            "cluster_deep_reason",  # 27B reasoning tier on primary brain node
            "cluster_parallel",     # Parallel fan-out across all online nodes
            "cluster_search_code",  # ChromaDB + holographic codebase search
            "cluster_speculative",  # 3-branch parallel + thinker judgment
            # acc_tools.py
            "cluster_classify",     # Instant task type + routing recommendation
            "research_parallel",    # arXiv + GitHub + HuggingFace + web fan-out
            "memory_extract",       # Auto-extract durable memories from conversation
            "self_learner_report",  # Query self-learner routing lessons
        ],
        "includes": []
    },

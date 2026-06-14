"""
FTTF Holographic RAG layer for the Hermes holographic memory plugin.

Wraps fttf_holo_rag.HoloRAG to give Hermes:
  - Semantic codebase search across all indexed projects (10000D Fourier HRR)
  - Hybrid vector + BM25 keyword search
  - Project-scoped search
  - Automatic prefetch: injects relevant code context before every turn

This is a separate layer from the SQLite fact store — both run together.
The fact store handles structured user/project facts; this handles codebase RAG.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Optional

logger = logging.getLogger(__name__)

# AI Command Center config paths (defaults — can override via Hermes config)
_ACC_DIR = os.environ.get(
    "HERMES_CLUSTER_DIR",
    r"C:\Users\akbon\Projects\AI_Command_Center",
)
_DEFAULT_CHROMA_PATH = os.path.join(_ACC_DIR, "chroma_db_storage")
_DEFAULT_HOLO_CACHE  = os.path.join(_DEFAULT_CHROMA_PATH, "holo_cache.pkl")
_DEFAULT_HOLO_HITS   = os.path.join(_DEFAULT_CHROMA_PATH, "holo_hits.json")


class FTTFLayer:
    """
    Thin wrapper around HoloRAG that integrates with the Hermes memory plugin.

    Designed to be embedded inside HolographicMemoryProvider alongside the
    existing SQLite fact store — they are independent and complementary.
    """

    def __init__(self, config: dict):
        self._config = config
        self._rag: Optional[object] = None  # HoloRAG instance, lazy-loaded
        self._lock = threading.Lock()
        self._ready = False
        self._init_error: Optional[str] = None

    # ------------------------------------------------------------------
    # Availability
    # ------------------------------------------------------------------

    @staticmethod
    def is_available() -> bool:
        try:
            import fttf_holo_rag  # noqa: F401
            return True
        except ImportError:
            return False

    # ------------------------------------------------------------------
    # Lazy initialization (runs in background thread on first use)
    # ------------------------------------------------------------------

    def initialize_async(self) -> None:
        """Kick off RAG initialization in a background thread."""
        t = threading.Thread(target=self._init_rag, daemon=True, name="fttf-init")
        t.start()

    def _init_rag(self) -> None:
        try:
            from fttf_holo_rag import HoloRAG, HoloConfig

            chroma_path = self._config.get("chroma_path", _DEFAULT_CHROMA_PATH)
            chroma_collection = self._config.get("chroma_collection", "my_codebase")
            ollama_url = self._config.get("ollama_url", "http://localhost:11434/api/embeddings")
            embed_model = self._config.get("embed_model", "nomic-embed-text")
            holo_cache = self._config.get("holo_cache_path", _DEFAULT_HOLO_CACHE)
            holo_hits  = self._config.get("holo_hits_path",  _DEFAULT_HOLO_HITS)

            cfg = HoloConfig(
                ollama_url=ollama_url,
                embed_model=embed_model,
                chroma_path=chroma_path,
                chroma_collection=chroma_collection,
                holo_cache_path=holo_cache,
                holo_hits_path=holo_hits,
                holo_dim=int(self._config.get("holo_dim", 10000)),
                holo_n_banks=int(self._config.get("holo_n_banks", 4)),
                holo_sharpen_p=float(self._config.get("holo_sharpen_p", 0.7)),
                holo_corvacs_a=float(self._config.get("holo_corvacs_a", 1.5)),
                holo_orth_enabled=bool(self._config.get("holo_orth_enabled", True)),
                holo_orth_iters=int(self._config.get("holo_orth_iters", 2)),
                holo_promote_threshold=int(self._config.get("holo_promote_threshold", 3)),
                max_snippet_chars=int(self._config.get("max_snippet_chars", 1500)),
            )

            with self._lock:
                self._rag = HoloRAG(cfg)
                self._ready = True
            logger.info("[FTTF] HoloRAG initialized — chroma: %s, collection: %s",
                        chroma_path, chroma_collection)
        except Exception as e:
            self._init_error = str(e)
            logger.warning("[FTTF] HoloRAG initialization failed: %s", e)

    # ------------------------------------------------------------------
    # Search API
    # ------------------------------------------------------------------

    def search(self, query: str, n_results: int = 5) -> str:
        """Vector search — returns LLM-ready text or empty string."""
        rag = self._get_rag()
        if rag is None:
            return ""
        try:
            result = rag.search(query)
            return result.to_text() if hasattr(result, "to_text") else str(result)
        except Exception as e:
            logger.debug("[FTTF] search failed: %s", e)
            return ""

    def keyword_search(self, query: str) -> str:
        """BM25 keyword search — good for identifiers, function names, exact strings."""
        rag = self._get_rag()
        if rag is None:
            return ""
        try:
            result = rag.keyword_search(query)
            return result.to_text() if hasattr(result, "to_text") else str(result)
        except Exception as e:
            logger.debug("[FTTF] keyword_search failed: %s", e)
            return ""

    def hybrid_search(self, query: str, alpha: float = 0.5) -> str:
        """Hybrid vector + keyword search. alpha=1.0 → pure vector, 0.0 → pure keyword."""
        rag = self._get_rag()
        if rag is None:
            return ""
        try:
            result = rag.hybrid_search(query, alpha=alpha)
            return result.to_text() if hasattr(result, "to_text") else str(result)
        except Exception as e:
            logger.debug("[FTTF] hybrid_search failed: %s", e)
            return ""

    def search_scoped(self, query: str, project: str) -> str:
        """Search within a specific project only."""
        rag = self._get_rag()
        if rag is None:
            return ""
        try:
            result = rag.search_scoped(query, project)
            return result.to_text() if hasattr(result, "to_text") else str(result)
        except Exception as e:
            logger.debug("[FTTF] search_scoped failed: %s", e)
            return ""

    def list_projects(self) -> str:
        """List all indexed projects."""
        rag = self._get_rag()
        if rag is None:
            return "FTTF RAG not ready."
        try:
            projects = rag.list_projects()
            if not projects:
                return "No projects indexed yet."
            return "Indexed projects:\n" + "\n".join(f"  - {p}" for p in projects)
        except Exception as e:
            return f"[FTTF] list_projects failed: {e}"

    def prefetch_context(self, query: str, max_chars: int = 2000) -> str:
        """
        Fast semantic search for prefetch injection before a turn.
        Returns a compact block of relevant code/doc context, or "".
        """
        if not self._ready or not query or len(query) < 5:
            return ""
        try:
            # Use hybrid search for prefetch — balanced between exact and semantic
            rag = self._get_rag()
            if rag is None:
                return ""
            result = rag.hybrid_search(query, alpha=0.6)
            text = result.to_text() if hasattr(result, "to_text") else str(result)
            if not text or "no results" in text.lower():
                return ""
            # Trim to max_chars to avoid bloating context
            if len(text) > max_chars:
                text = text[:max_chars] + "\n... [truncated]"
            return f"## Codebase Context (FTTF Holographic RAG)\n{text}"
        except Exception as e:
            logger.debug("[FTTF] prefetch_context failed: %s", e)
            return ""

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def status(self) -> str:
        if self._init_error:
            return f"FTTF RAG error: {self._init_error}"
        if not self._ready:
            return "FTTF RAG initializing..."
        try:
            projects = self._rag.list_projects()  # type: ignore[union-attr]
            return f"FTTF RAG ready — {len(projects)} project(s) indexed"
        except Exception:
            return "FTTF RAG ready"

    def _get_rag(self):
        with self._lock:
            return self._rag if self._ready else None

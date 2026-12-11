"""LlamaIndex retriever adapter for MemoraOS.

Install ``llama-index-core`` (or ``pip install 'memoraos[llamaindex]'``) to use ``MemoraOSLlamaRetriever`` inside
LlamaIndex pipelines. Returns an empty list when MemoraOS has no supporting evidence.
"""

from __future__ import annotations

from typing import Any

from ..engine import MemoryOS

try:
    from llama_index.core.retrievers import BaseRetriever as _LlamaBase  # type: ignore[import-not-found]
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency
    _LlamaBase = object  # type: ignore[assignment,misc]
    NodeWithScore = None  # type: ignore[assignment,misc]
    QueryBundle = None  # type: ignore[assignment,misc]
    TextNode = None  # type: ignore[assignment,misc]


class MemoraOSLlamaRetriever(_LlamaBase):  # type: ignore[valid-type,misc]
    """LlamaIndex ``BaseRetriever`` backed by a local MemoraOS store."""

    def __init__(
        self,
        memory: MemoryOS,
        *,
        user_id: str,
        tenant_id: str = "default",
        top_k: int = 5,
        as_of: str | None = None,
        include_unsupported: bool = False,
    ):
        self.memory = memory
        self.user_id = user_id
        self.tenant_id = tenant_id
        self.top_k = top_k
        self.as_of = as_of
        self.include_unsupported = include_unsupported
        if _LlamaBase is not object:
            super().__init__()

    def _retrieve(self, query_bundle: Any) -> list[Any]:
        query = query_bundle.query_str if hasattr(query_bundle, "query_str") else str(query_bundle)
        res = self.memory.recall(
            query, user_id=self.user_id, tenant_id=self.tenant_id, top_k=self.top_k, as_of=self.as_of,
        )
        if not res.supported and not self.include_unsupported:
            return []
        out = []
        for ev in res.evidence:
            meta = {
                "memory_id": ev.memory_id,
                "source_id": ev.source_id,
                "kind": ev.kind,
                "verification": ev.verification,
                "span_start": ev.span_start,
                "span_end": ev.span_end,
                "quote_sha256": ev.quote_sha256,
                "status": res.status,
                "answer": res.answer,
            }
            if TextNode is not None and NodeWithScore is not None:
                out.append(NodeWithScore(node=TextNode(text=ev.excerpt, metadata=meta), score=float(ev.score)))
            else:
                out.append({"text": ev.excerpt, "score": float(ev.score), "metadata": meta})
        return out

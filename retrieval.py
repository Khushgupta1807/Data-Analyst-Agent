"""Public retrieval functions for callers using the original module."""

from rag.documents import chunks
from rag.search import DocumentCache, encoder, retrieve

__all__ = ["DocumentCache", "chunks", "encoder", "retrieve"]

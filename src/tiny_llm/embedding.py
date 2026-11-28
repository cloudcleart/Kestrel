# Compatibility shim: moved to tiny_llm.models.layers.embedding.

from .models.layers.embedding import Embedding, QuantizedEmbedding  # noqa: F401

__all__ = ["Embedding", "QuantizedEmbedding"]

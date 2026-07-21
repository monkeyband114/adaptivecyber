"""Private RAG pipeline: ingest -> access-controlled retrieve -> generate ->
validate output. Runs only for prompts the middleware passed."""

from .pipeline import RagPipeline, RagResult

__all__ = ["RagPipeline", "RagResult"]

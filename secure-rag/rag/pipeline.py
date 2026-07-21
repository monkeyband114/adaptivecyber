"""RAG pipeline orchestrator: retrieve -> assemble -> generate -> handle output.

This runs ONLY for prompts the middleware passed. It ties the access-controlled
retriever, the private generator and the output handler together and returns a
structured, validated answer with its sources.

Lazy singletons keep the heavy models (embedder, LLM) loaded once per process.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import config
from .generator import INSUFFICIENT, Generator
from .output_handler import handle_output
from .retriever import Retriever


@dataclass
class RagResult:
    answer: str | None
    grounded: bool
    retrieved_sources: list[dict] = field(default_factory=list)
    backend: str = ""
    output_modified: bool = False
    removed_from_output: list[str] = field(default_factory=list)
    note: str = ""


class RagPipeline:
    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever = retriever
        self.generator = generator

    @classmethod
    def load(cls) -> "RagPipeline":
        return cls(Retriever.load(), Generator.load())

    def answer(self, query: str, role: str, k: int = config.TOP_K) -> RagResult:
        # a. + b. embed + retrieve top-k with document-level access control.
        chunks = self.retriever.retrieve(query, role=role, k=k)
        sources = [c.source_dict() for c in chunks]

        if not chunks:
            # OWASP LLM09: no eligible context -> refuse rather than hallucinate.
            return RagResult(
                answer=INSUFFICIENT, grounded=False, retrieved_sources=[],
                backend=self.generator.backend,
                note=("No documents matched, or none were permitted for this "
                      "role."))

        # c. + d. assemble grounded prompt and generate with the private LLM.
        context_blocks = [c.text for c in chunks]
        gen = self.generator.generate(query, context_blocks)

        # e. validate/sanitise the output before returning (LLM05/LLM07/LLM02).
        handled = handle_output(gen.answer)

        return RagResult(
            answer=handled.answer,
            grounded=gen.grounded and handled.answer.lower() != INSUFFICIENT,
            retrieved_sources=sources,
            backend=gen.backend,
            output_modified=handled.modified,
            removed_from_output=handled.removed,
        )

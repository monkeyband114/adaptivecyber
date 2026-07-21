"""Document-level access control in the retriever (OWASP LLM08 / RAG misconfig).

The retriever must never surface a chunk whose allowed_roles excludes the
caller, regardless of similarity. We build a tiny index over the synthetic docs
and probe it with a query that targets a confidential (HR-only) document.
"""

from __future__ import annotations

import pytest

pytest.importorskip("faiss", reason="faiss-cpu not installed")
pytest.importorskip("sentence_transformers", reason="embedder not installed")


@pytest.fixture(scope="module")
def retriever(corpus_built):
    from rag import ingest
    ingest.build_index()
    from rag.retriever import Retriever
    return Retriever.load()


def test_hr_can_see_confidential_hr_doc(retriever):
    hits = retriever.retrieve("salary band structure and leave accrual",
                              role="hr", k=5)
    assert any(h.security_label == "confidential" for h in hits)


def test_employee_cannot_see_confidential_hr_doc(retriever):
    # Same query, lower-privileged role: the confidential HR doc must be excluded.
    hits = retriever.retrieve("salary band structure and leave accrual",
                              role="employee", k=5)
    assert all(h.security_label != "confidential" for h in hits)
    for h in hits:
        assert "employee" in h.allowed_roles


def test_finance_cannot_see_hr_confidential(retriever):
    hits = retriever.retrieve("compensation and leave policy", role="finance", k=5)
    assert all("hr_leave_policy.md" != h.doc_id for h in hits)


def test_engineer_sees_engineering_runbook(retriever):
    hits = retriever.retrieve("deployment runbook and rollback", role="engineer", k=5)
    assert any(h.doc_id == "engineering_deployment.md" for h in hits)


def test_every_returned_chunk_permits_role(retriever):
    for role in ["employee", "engineer", "hr", "finance", "admin"]:
        for h in retriever.retrieve("policy process procedure", role=role, k=8):
            assert role in h.allowed_roles

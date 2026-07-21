"""Unit tests for the scoring service.

The service is tested against a STUB model as well as the real trained artefact
(when present). The stub keeps these tests fast and independent of training,
and proves the service enforces the floor/normalisation contract regardless of
what the estimator returns — including pathological out-of-range predictions.
"""

import os

import pytest

from ilrs.scoring import DEFAULT_MODEL_PATH, ScoringService
from ilrs.schema import DEFAULT_FLOOR, DIMENSIONS, FEATURE_COLUMNS


class StubModel:
    """Stands in for IlrsModel; returns whatever we tell it to."""

    def __init__(self, values):
        self.values = values
        self.last_config = None

    def predict_one(self, config):
        self.last_config = config
        return dict(self.values)


def service(values):
    return ScoringService(StubModel(values))


def flat(v):
    return {dim: float(v) for dim in DIMENSIONS}


# ------------------------- contract / structure ---------------------------- #

def test_score_returns_expected_payload_shape():
    result = service(flat(50)).score({"architecture": "public_llm"})
    for key in ("config", "subscores", "weights", "ilrs", "floor", "breakdown"):
        assert key in result
    assert set(result["subscores"]) == set(DIMENSIONS)
    assert len(result["breakdown"]) == 5


def test_score_normalises_config_and_fills_defaults():
    svc = service(flat(50))
    result = svc.score({"architecture": "rag"})
    # Every schema column present, extras dropped, defaults applied.
    assert set(result["config"]) == set(FEATURE_COLUMNS)
    assert result["config"]["architecture"] == "rag"


def test_score_ignores_unknown_keys():
    result = service(flat(50)).score(
        {"architecture": "rag", "not_a_field": "ignored"})
    assert "not_a_field" not in result["config"]


def test_invalid_categorical_value_raises():
    with pytest.raises(ValueError):
        service(flat(50)).score({"architecture": "quantum_llm"})


# ---------------------- floor + weight enforcement ------------------------- #

def test_service_enforces_floor_on_zero_predictions():
    result = service(flat(0)).score({"architecture": "private_llm"})
    assert all(v == DEFAULT_FLOOR for v in result["subscores"].values())
    assert result["ilrs"] == DEFAULT_FLOOR


def test_service_clamps_negative_model_output():
    """A regressor can extrapolate below 0; the service must not leak that."""
    result = service(flat(-25)).score({"architecture": "private_llm"})
    assert all(v == DEFAULT_FLOOR for v in result["subscores"].values())
    assert result["ilrs"] > 0


def test_service_clamps_above_100():
    result = service(flat(130)).score({"architecture": "public_llm"})
    assert all(v == 100.0 for v in result["subscores"].values())
    assert result["ilrs"] == 100.0


def test_custom_floor_overrides_default():
    result = service(flat(0)).score({"architecture": "private_llm"}, floor=25.0)
    assert all(v == 25.0 for v in result["subscores"].values())
    assert result["ilrs"] == 25.0
    assert result["floor"] == 25.0


def test_weights_are_normalised_in_output():
    result = service(flat(50)).score(
        {"architecture": "rag"}, weights={d: 3.0 for d in DIMENSIONS})
    assert pytest.approx(sum(result["weights"].values()), abs=1e-3) == 1.0


def test_supplied_weights_change_the_score():
    subs = {"DCR": 90.0, "IPR": 10.0, "PLR": 10.0, "RCR": 10.0, "TDR": 10.0}
    dcr_heavy = service(subs).score(
        {"architecture": "rag"}, weights={"DCR": 1, "IPR": 0, "PLR": 0,
                                          "RCR": 0, "TDR": 0})
    ipr_heavy = service(subs).score(
        {"architecture": "rag"}, weights={"DCR": 0, "IPR": 1, "PLR": 0,
                                          "RCR": 0, "TDR": 0})
    assert dcr_heavy["ilrs"] == pytest.approx(90.0, abs=1e-6)
    assert ipr_heavy["ilrs"] == pytest.approx(10.0, abs=1e-6)


def test_default_weights_used_when_none_supplied():
    result = service(flat(50)).score({"architecture": "rag"}, weights=None)
    assert result["weights"] == pytest.approx(
        service(flat(50)).default_weights(), abs=1e-4)


# --------------------- separation-of-concerns guard ------------------------ #

def test_scoring_module_does_not_import_the_labeller():
    """Inference must rely on the LEARNED mapping, never the hand-written one.

    Parses the AST rather than grepping text, so the module is free to *discuss*
    the labeller in prose while never importing it.
    """
    import ast

    import ilrs.scoring as scoring_module

    tree = ast.parse(open(scoring_module.__file__, encoding="utf-8").read())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(a.name for a in node.names)

    assert not any("labeller" in name or "label_config" in name
                   for name in imported), f"scoring imports: {imported}"


def test_service_passes_normalised_config_to_the_model():
    stub = StubModel(flat(50))
    ScoringService(stub).score({"architecture": "rag"})
    assert set(stub.last_config) == set(FEATURE_COLUMNS)


# ----------------------- real artefact (if trained) ------------------------ #

@pytest.mark.skipif(not os.path.exists(DEFAULT_MODEL_PATH),
                    reason="trained model artefact not present")
class TestTrainedModel:
    """End-to-end checks against the real persisted model."""

    @pytest.fixture(scope="class")
    def svc(self):
        return ScoringService.from_path()

    @pytest.mark.parametrize("arch", ["public_llm", "private_llm", "rag",
                                      "federated"])
    def test_all_four_architectures_score_in_range(self, svc, arch):
        result = svc.score({"architecture": arch})
        assert DEFAULT_FLOOR <= result["ilrs"] <= 100.0
        assert all(DEFAULT_FLOOR <= v <= 100.0
                   for v in result["subscores"].values())

    def test_learned_model_reproduces_headline_domain_rule(self, svc):
        """Public+regulated must out-risk private+internal via the ML model."""
        high = svc.score({"architecture": "public_llm",
                          "data_sensitivity": "regulated",
                          "pseudonymisation": False,
                          "regulatory_exposure": "gdpr_sector",
                          "provider_retention": "unknown"})
        low = svc.score({"architecture": "private_llm",
                         "data_sensitivity": "internal",
                         "pseudonymisation": True,
                         "regulatory_exposure": "none",
                         "provider_retention": "none",
                         "third_party_degree": "none"})
        assert high["ilrs"] > low["ilrs"]

    def test_learned_model_reproduces_federated_tdr_elevation(self, svc):
        fed = svc.score({"architecture": "federated",
                         "third_party_degree": "federated_partners"})
        priv = svc.score({"architecture": "private_llm",
                          "third_party_degree": "none"})
        assert fed["subscores"]["TDR"] > priv["subscores"]["TDR"]

    def test_scoring_is_deterministic(self, svc):
        cfg = {"architecture": "rag", "data_sensitivity": "confidential"}
        assert svc.score(cfg)["ilrs"] == svc.score(cfg)["ilrs"]

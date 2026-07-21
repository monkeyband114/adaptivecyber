"""Unit tests for the transparent labelling function.

These assert the DIRECTIONAL domain rules stated in the design (a public LLM on
regulated data must out-risk a private LLM on internal data, federated carries
elevated TDR, mitigations reduce risk, the residual floor holds). Tests run the
labeller in deterministic mode (rng=None) so reasoning is exact.
"""

import pytest

from ilrs.labeller import label_config
from ilrs.schema import DEFAULT_FLOOR, DIMENSIONS, normalise_config


def cfg(**overrides):
    """Build a normalised config from defaults + overrides."""
    return normalise_config(overrides)


def label(**overrides):
    """Deterministically label a config (no noise)."""
    return label_config(cfg(**overrides), rng=None)


# ------------------------------ structure ---------------------------------- #

def test_label_returns_all_five_dimensions_in_range():
    scores = label()
    assert set(scores) == set(DIMENSIONS)
    assert all(DEFAULT_FLOOR <= v <= 100.0 for v in scores.values())


@pytest.mark.parametrize("arch", ["public_llm", "private_llm", "rag", "federated"])
def test_all_four_architectures_are_labellable(arch):
    scores = label(architecture=arch,
                   rag_doc_access_control="fine" if arch == "rag" else "n/a")
    assert set(scores) == set(DIMENSIONS)
    assert all(DEFAULT_FLOOR <= v <= 100.0 for v in scores.values())


# --------------------------- residual floor -------------------------------- #

def test_floor_holds_under_maximum_mitigation():
    """Even the most-mitigated configuration cannot score 0 on any dimension."""
    scores = label(
        architecture="private_llm", data_sensitivity="public",
        provider_retention="none", regulatory_exposure="none",
        third_party_degree="none", pseudonymisation=True,
        encryption_in_transit=True, encryption_at_rest=True,
        finetune_proprietary=False, prompt_contains_ip=False,
        data_residency_controlled=True, human_review=True,
    )
    assert all(v >= DEFAULT_FLOOR for v in scores.values())
    assert all(v > 0 for v in scores.values())


def test_custom_floor_is_respected():
    scores = label_config(
        cfg(architecture="private_llm", data_sensitivity="public",
            pseudonymisation=True, data_residency_controlled=True,
            human_review=True, third_party_degree="none",
            provider_retention="none"),
        floor=20.0, rng=None)
    assert all(v >= 20.0 for v in scores.values())


def test_scores_never_exceed_100():
    scores = label(
        architecture="public_llm", data_sensitivity="regulated",
        provider_retention="unknown", regulatory_exposure="gdpr_sector",
        third_party_degree="federated_partners", pseudonymisation=False,
        encryption_in_transit=False, encryption_at_rest=False,
        finetune_proprietary=True, prompt_contains_ip=True,
    )
    assert all(v <= 100.0 for v in scores.values())


# ------------------------ core domain directions --------------------------- #

def test_public_llm_on_regulated_data_outranks_private_on_internal():
    """The headline rule from the design."""
    public = label(architecture="public_llm", data_sensitivity="regulated",
                   pseudonymisation=False, regulatory_exposure="gdpr_sector",
                   provider_retention="unknown")
    private = label(architecture="private_llm", data_sensitivity="internal",
                    pseudonymisation=True, regulatory_exposure="none",
                    provider_retention="none", third_party_degree="none")
    for dim in ("DCR", "PLR", "RCR"):
        assert public[dim] > private[dim], f"{dim} should be higher for public"


def test_federated_carries_elevated_tdr_versus_private():
    fed = label(architecture="federated", third_party_degree="federated_partners")
    priv = label(architecture="private_llm", third_party_degree="none")
    assert fed["TDR"] > priv["TDR"]


def test_federated_tdr_exceeds_its_own_dcr_baseline():
    """Federation keeps raw data local (lower DCR) but adds partner risk."""
    fed = label(architecture="federated", third_party_degree="federated_partners",
                data_sensitivity="confidential")
    assert fed["TDR"] > fed["DCR"]


# ------------------------------ modifiers ---------------------------------- #

def test_rising_data_sensitivity_monotonically_raises_risk():
    order = ["public", "internal", "confidential", "regulated"]
    dcr = [label(data_sensitivity=s)["DCR"] for s in order]
    assert dcr == sorted(dcr), "DCR must be non-decreasing in sensitivity"
    plr = [label(data_sensitivity=s)["PLR"] for s in order]
    assert plr == sorted(plr)


def test_pseudonymisation_reduces_privacy_risk():
    with_p = label(architecture="public_llm", data_sensitivity="regulated",
                   pseudonymisation=True)
    without = label(architecture="public_llm", data_sensitivity="regulated",
                    pseudonymisation=False)
    assert with_p["PLR"] < without["PLR"]


def test_unknown_retention_riskier_than_none():
    unknown = label(provider_retention="unknown")
    none = label(provider_retention="none")
    assert unknown["DCR"] > none["DCR"]
    assert unknown["TDR"] > none["TDR"]


def test_regulatory_exposure_raises_compliance_risk():
    order = ["none", "gdpr", "gdpr_sector"]
    rcr = [label(regulatory_exposure=r)["RCR"] for r in order]
    assert rcr == sorted(rcr)
    assert rcr[0] < rcr[-1]


def test_third_party_degree_monotonically_raises_tdr():
    order = ["none", "single", "multiple", "federated_partners"]
    tdr = [label(third_party_degree=d)["TDR"] for d in order]
    assert tdr == sorted(tdr)


def test_finetuning_on_proprietary_data_raises_ip_risk():
    ft = label(finetune_proprietary=True)
    no_ft = label(finetune_proprietary=False)
    assert ft["IPR"] > no_ft["IPR"]


def test_ip_in_prompts_raises_ip_risk():
    assert label(prompt_contains_ip=True)["IPR"] > \
           label(prompt_contains_ip=False)["IPR"]


def test_encryption_reduces_confidentiality_risk():
    enc = label(encryption_at_rest=True, encryption_in_transit=True)
    plain = label(encryption_at_rest=False, encryption_in_transit=False)
    assert enc["DCR"] < plain["DCR"]


def test_residency_control_reduces_regulatory_risk():
    assert label(data_residency_controlled=True)["RCR"] < \
           label(data_residency_controlled=False)["RCR"]


# ----------------------- RAG access control rule --------------------------- #

def test_rag_without_access_control_riskier_than_fine_grained():
    none = label(architecture="rag", rag_doc_access_control="none")
    fine = label(architecture="rag", rag_doc_access_control="fine")
    assert none["DCR"] > fine["DCR"]
    assert none["IPR"] > fine["IPR"]


def test_rag_access_control_ignored_for_non_rag_architectures():
    """access control is a RAG-only lever; it must not move a private LLM."""
    a = label(architecture="private_llm", rag_doc_access_control="n/a")
    b = label_config({**cfg(architecture="private_llm"),
                      "rag_doc_access_control": "none"}, rng=None)
    assert a == b


# ------------------------------- noise ------------------------------------- #

def test_deterministic_without_rng():
    assert label(architecture="rag") == label(architecture="rag")


def test_noise_perturbs_labels_but_respects_bounds():
    import numpy as np
    base = label(architecture="rag")
    noisy = label_config(cfg(architecture="rag"),
                         rng=np.random.default_rng(0), noise_sigma=4.0)
    assert noisy != base  # noise actually applied
    assert all(DEFAULT_FLOOR <= v <= 100.0 for v in noisy.values())

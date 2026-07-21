"""Unit tests for aggregation: weight normalisation, residual floor, ILRS math."""

import pytest

from ilrs.aggregation import aggregate, apply_floor, floor_subscores
from ilrs.schema import DEFAULT_FLOOR, DEFAULT_WEIGHTS, DIMENSIONS, normalise_weights


# --------------------------- residual floor -------------------------------- #

def test_apply_floor_raises_below_floor_values():
    assert apply_floor(0.0) == DEFAULT_FLOOR
    assert apply_floor(-50.0) == DEFAULT_FLOOR
    assert apply_floor(2.0, floor=5.0) == 5.0


def test_apply_floor_clamps_ceiling_at_100():
    assert apply_floor(140.0) == 100.0
    assert apply_floor(100.0) == 100.0


def test_apply_floor_passes_through_in_range_values():
    assert apply_floor(42.5) == 42.5


def test_custom_floor_is_honoured():
    assert apply_floor(1.0, floor=12.0) == 12.0


def test_floor_subscores_applies_to_every_dimension():
    zeros = {dim: 0.0 for dim in DIMENSIONS}
    floored = floor_subscores(zeros, floor=5.0)
    assert all(v == 5.0 for v in floored.values())
    assert set(floored) == set(DIMENSIONS)


def test_no_mitigation_combination_can_reach_zero():
    """The core residual-risk guarantee: overall ILRS never hits 0."""
    result = aggregate({dim: 0.0 for dim in DIMENSIONS}, floor=5.0)
    assert result["ilrs"] == 5.0
    assert all(v == 5.0 for v in result["subscores"].values())
    assert result["ilrs"] > 0


# ------------------------ weight normalisation ----------------------------- #

def test_normalise_weights_none_returns_default_summing_to_one():
    w = normalise_weights(None)
    assert pytest.approx(sum(w.values()), abs=1e-9) == 1.0
    assert w == pytest.approx(DEFAULT_WEIGHTS, abs=1e-9)


def test_normalise_weights_rescales_arbitrary_positive_values():
    w = normalise_weights({d: 2.0 for d in DIMENSIONS})  # all equal -> 0.2 each
    assert pytest.approx(sum(w.values()), abs=1e-9) == 1.0
    assert all(pytest.approx(v, abs=1e-9) == 0.2 for v in w.values())


def test_normalise_weights_preserves_ratio():
    w = normalise_weights({"DCR": 3, "IPR": 1, "PLR": 1, "RCR": 1, "TDR": 0})
    assert pytest.approx(sum(w.values()), abs=1e-9) == 1.0
    assert pytest.approx(w["DCR"], abs=1e-9) == 0.5   # 3/6
    assert pytest.approx(w["TDR"], abs=1e-9) == 0.0


def test_missing_dimensions_default_to_zero():
    w = normalise_weights({"DCR": 1.0})
    assert pytest.approx(w["DCR"], abs=1e-9) == 1.0
    assert all(pytest.approx(w[d], abs=1e-9) == 0.0
               for d in DIMENSIONS if d != "DCR")


def test_all_zero_weights_fall_back_to_defaults():
    w = normalise_weights({d: 0.0 for d in DIMENSIONS})
    assert pytest.approx(sum(w.values()), abs=1e-9) == 1.0
    assert w == pytest.approx(DEFAULT_WEIGHTS, abs=1e-9)


def test_negative_weight_is_rejected():
    with pytest.raises(ValueError):
        normalise_weights({"DCR": -1.0, "IPR": 2.0})


# ---------------------------- ILRS arithmetic ------------------------------ #

def test_ilrs_equals_weighted_sum():
    subs = {"DCR": 80.0, "IPR": 40.0, "PLR": 60.0, "RCR": 20.0, "TDR": 10.0}
    weights = {"DCR": 0.25, "IPR": 0.20, "PLR": 0.25, "RCR": 0.20, "TDR": 0.10}
    expected = 80*0.25 + 40*0.20 + 60*0.25 + 20*0.20 + 10*0.10  # = 48.0
    result = aggregate(subs, weights=weights)
    assert pytest.approx(result["ilrs"], abs=1e-6) == expected


def test_unnormalised_weights_give_same_result_as_normalised():
    subs = {"DCR": 80.0, "IPR": 40.0, "PLR": 60.0, "RCR": 20.0, "TDR": 10.0}
    a = aggregate(subs, weights={d: 1.0 for d in DIMENSIONS})    # sums to 5
    b = aggregate(subs, weights={d: 0.2 for d in DIMENSIONS})    # sums to 1
    assert pytest.approx(a["ilrs"], abs=1e-6) == b["ilrs"]


def test_aggregate_returns_normalised_weights_summing_to_one():
    result = aggregate({d: 50.0 for d in DIMENSIONS},
                       weights={"DCR": 7, "IPR": 3, "PLR": 5, "RCR": 5, "TDR": 0})
    assert pytest.approx(sum(result["weights"].values()), abs=1e-3) == 1.0


def test_breakdown_contributions_sum_to_ilrs():
    subs = {"DCR": 70.0, "IPR": 30.0, "PLR": 55.0, "RCR": 25.0, "TDR": 90.0}
    result = aggregate(subs)
    total = sum(row["weighted_contribution"] for row in result["breakdown"])
    assert pytest.approx(total, abs=0.05) == result["ilrs"]


def test_breakdown_covers_all_five_dimensions_with_names():
    result = aggregate({d: 50.0 for d in DIMENSIONS})
    assert len(result["breakdown"]) == 5
    assert {r["dimension"] for r in result["breakdown"]} == set(DIMENSIONS)
    assert all(r["name"] for r in result["breakdown"])


def test_ilrs_bounded_by_min_and_max_subscore():
    """A convex combination cannot exceed its extremes."""
    subs = {"DCR": 30.0, "IPR": 40.0, "PLR": 50.0, "RCR": 60.0, "TDR": 70.0}
    result = aggregate(subs)
    assert 30.0 <= result["ilrs"] <= 70.0


def test_max_risk_config_yields_100():
    result = aggregate({d: 100.0 for d in DIMENSIONS})
    assert pytest.approx(result["ilrs"], abs=1e-6) == 100.0

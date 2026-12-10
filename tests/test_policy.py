import pytest
from nm02.policy import Candidate, select
from nm02.cli import extract_bench, extract_ppl


def c(name, ppl, pp, tg, rss=500, disk=400):
    return Candidate(name, ppl, pp, tg, rss, disk)


def test_quality_gate_rejects_fast_wrong_model():
    models = {"BF16": c("BF16", 10, 20, 10), "Q4": c("Q4", 12, 200, 100)}
    assert select(models)["selected"] == "BF16"


def test_memory_gate_and_speed():
    models = {"BF16": c("BF16", 10, 20, 10, 1800), "Q4": c("Q4", 10.2, 50, 40, 500)}
    assert select(models, memory_budget_mib=800)["selected"] == "Q4"


def test_transition_cost_can_prevent_switch():
    models = {"BF16": c("BF16", 10, 20, 10), "Q4": c("Q4", 10.2, 50, 40)}
    assert select(models, resident="BF16", transition_seconds=100)["selected"] == "BF16"


def test_no_legal_candidate_is_explicit():
    models = {"BF16": c("BF16", 10, 20, 10, 1800)}
    assert select(models, memory_budget_mib=100)["selected"] is None


def test_invalid_measurements_fail_closed():
    with pytest.raises(ValueError):
        c("Q4", float("nan"), 20, 10)


def test_parsers():
    text = 'other logs\n[{"n_prompt":128,"n_gen":0,"avg_ts":150.0},{"n_prompt":0,"n_gen":64,"avg_ts":30.0}]'
    assert extract_bench(text) == (150, 30)
    assert extract_ppl("Final estimate: PPL = 12.3400") == 12.34
    with pytest.raises(ValueError):
        extract_ppl("missing result")

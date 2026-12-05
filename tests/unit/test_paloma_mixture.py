import hashlib
import math

import numpy as np
import pytest

from scripts.flock_checkpoints import DEV_POLICY, POLICY, scheduled_steps
from scripts.paloma_mixture import BATCH, GROUPS, allocations, capacities, swarm
from scripts.paloma_mixture_dev import SUITES, aggregate, document_texts, validation_folds
from scripts.paloma_mixture_fit import fit_mixture, fit_scale, optimize, predict_scale, resampled_scores
from scripts.train_dclm_150m import MODEL_SIZES, validate_extension


def corpus():
    return {"source_totals": {slot: {"original_tokens": 1_000_000_000, "substitute_tokens": 500_000_000}
                              for members in GROUPS.values() for slot in members}}


def test_mixture_apportionment_and_disjoint_held_out_design():
    data = corpus()
    caps = capacities(data)
    rows = swarm(data)
    assert [row["id"] for row in rows if row["held_out"]] == ["p28", "p29", "p30", "p31"]
    assert rows == swarm(data)
    budget = BATCH * 100
    actual = allocations(data, caps / caps.sum(), budget)
    assert sum(actual.values()) == budget
    assert all(actual[slot, "native"] == pytest.approx(2 * actual[slot, "proxy"], abs=2)
               for slot, mode in actual if mode == "native")
    with pytest.raises(ValueError, match="capacity"):
        allocations(data, [0, 1, 0, 0, 0, 0, 0, 0], BATCH * 20_000)


def test_dev_folds_are_disjoint_and_reject_test_rows():
    rows = [{"_hf_split": "validation", "_hf_config": suite, "source_json": '{"subdomain":"d"}',
             "text": f"{suite} document {i}"} for suite in SUITES for i in range(100)]
    folds = validation_folds(rows)
    assert {row["id"] for row in folds["a"]}.isdisjoint(row["id"] for row in folds["b"])
    assert all(row["id"] == hashlib.sha256(row["text"].encode()).hexdigest()
               for docs in folds.values() for row in docs)
    assert aggregate([{**row, "bits": 3, "bytes": 2} for row in folds["a"]]) == dict.fromkeys(SUITES, 1.5)
    with pytest.raises(ValueError, match="validation only"):
        validation_folds([*rows, {**rows[0], "_hf_split": "test"}])


def test_ptb_concat_can_provide_two_validation_folds():
    ptb = "".join(f"penn treebank sentence {i}\n" for i in range(8000))
    blocks = list(document_texts("ptb", ptb))
    assert "".join(blocks) == ptb
    assert len(blocks) > 2 and all(block.endswith("\n") for block in blocks)
    rows = [{"_hf_split": "validation", "_hf_config": suite, "source_json": '{"subdomain":"d"}',
             "text": f"{suite} sample {i}"} for suite in SUITES if suite != "ptb" for i in range(20)]
    folds = validation_folds([*rows, {**rows[0], "_hf_config": "ptb", "text": ptb}])
    assert all(any(row["suite"] == "ptb" for row in docs) for docs in folds.values())


def test_mixture_scaling_decreases_with_size_and_budget():
    data = corpus()
    caps = capacities(data)
    prior = caps / caps.sum()
    variants = [{"weights": row["weights"], "suites": dict.fromkeys(SUITES, 1.3 - 0.2 * row["weights"][0])}
                for row in swarm(data)]
    mixture = fit_mixture(variants, prior)
    proposal = optimize(mixture, caps, 4_000_000_000)
    assert proposal.sum() == pytest.approx(1)
    assert proposal[0] > prior[0]
    assert np.all(proposal * 4_000_000_000 <= caps + 1)
    rows = [{"weights": prior, "parameters": n, "tokens": d, "suites": dict.fromkeys(
        SUITES, 0.75 + 200 / n ** 0.4 + 7000 / d ** 0.5)}
        for n in (60_000_000, 150_000_000, 750_000_000) for d in (600_000_000, 1_500_000_000, 4_000_000_000)]
    scaling = fit_scale(rows, mixture)
    prediction = predict_scale(scaling, mixture, prior, 1_000_000_000, [600_000_000, 4_000_000_000])
    assert prediction.shape == (2, 9)
    assert np.all(prediction[0] > prediction[1])


def test_resampling_preserves_paired_domain_differences():
    docs = [{"suite": suite, "domain": domain, "id": suite + domain, "bits": 2 + i, "bytes": 2}
            for suite in SUITES for i, domain in enumerate(("d1", "d2"))]
    left = {"fold": "a", "documents": docs}
    right = {"fold": "a", "documents": [{**row, "bits": row["bits"] + row["bytes"] / 4}
                                      for row in docs]}
    a, b = resampled_scores((left, right), np.random.default_rng(3))
    assert all(b["suites"][key] - a["suites"][key] == pytest.approx(0.25) for key in SUITES)


def test_extension_protects_data_recipe_and_warmup():
    parent = {"planned_steps": 1000, "planned_tokens": BATCH * 1000, "warmup_steps": 76, "seed": 42,
              "dataset": ["packed", 1], "eval_policy": DEV_POLICY,
              "schedule": {"warmup_ratio": 76 / 1000, "decay_ratio": 0.4}}
    saved = {"config": parent, "step": 600, "tokens": 600 * BATCH, "cursor": (0, 600 * 32, 0),
             "scheduler": {"update": 601}, "next_hash": "same-next-batch"}
    child = {**parent, "planned_steps": 2000, "planned_tokens": BATCH * 2000,
             "schedule": {**parent["schedule"], "warmup_ratio": math.nextafter(76 / 2000, math.inf)}}
    validate_extension(saved, child, 600)
    with pytest.raises(ValueError, match="configuration differs"):
        validate_extension(saved, {**child, "dataset": ["other", 1]}, 600)
    with pytest.raises(ValueError, match="pre-decay"):
        validate_extension(saved, {**child, "eval_policy": POLICY}, 600)


def test_final_eval_schedule_keeps_only_the_endpoint():
    assert MODEL_SIZES["1b"].num_parameters() == 995_432_704
    assert MODEL_SIZES["60m"].num_parameters() == 58_692_480
    assert scheduled_steps(228881, {"eval_final_only": True, "checkpoint_every": 5000}) == (228881,)

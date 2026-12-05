from dataclasses import replace

import numpy as np
import torch

from scripts.train_dclm_150m import (
    ADAM_DECAY_CONSTANT,
    MODEL,
    OPTIMIZER,
    SCHEDULE,
    TOKENS_PER_STEP,
    TOTAL_STEPS,
    build_legacy_optimizer,
    build_model,
    build_optimizer,
    learning_rates,
    packed_batches,
)
from upwash.adaptor import build_llama_model
from upwash.components.schedulers.wsd import build_wsd_scheduler


TINY = replace(MODEL, vocab_size=32, n_layers=2, d_model=16, d_ff=32,
               n_heads=2, n_kv_heads=1, max_seq_len=8)


def test_complete_batch_packing_and_mid_document_resume():
    docs = [(0, 2, [0, 1]), (0, 3, list(range(2, 12))), (1, 0, list(range(12, 19)))]
    batches = list(packed_batches(iter(docs), cursor=(0, 0, 0), seq_len=3, batch_size=2))
    first, cursor = batches[0]
    np.testing.assert_array_equal(first, [[0, 1, 2, 3], [3, 4, 5, 6]])
    assert cursor == (0, 3, 4)
    resumed = list(packed_batches(iter(docs[1:]), cursor=cursor, seq_len=3, batch_size=2))
    assert len(resumed) == len(batches) - 1
    for (actual, actual_cursor), (expected, expected_cursor) in zip(resumed, batches[1:]):
        np.testing.assert_array_equal(actual, expected)
        assert actual_cursor == expected_cursor


def test_residual_scales_each_branch_and_survives_checkpoint_reload(tmp_path):
    model = build_model(TINY).eval()
    reference = build_llama_model(TINY).eval()
    reference.load_state_dict(model.state_dict())
    for expected, actual in zip(reference.model.layers, model.model.layers, strict=True):
        # Run a decoder directly with constant projections. Norms and attention
        # inputs can't confound the two individual residual contributions.
        for layer in (expected, actual):
            layer.self_attn.forward = lambda hidden_states, **_: (torch.ones_like(hidden_states), None)
            layer.mlp.forward = lambda hidden_states: torch.full_like(hidden_states, 2)
        hidden = torch.zeros(1, 1, TINY.d_model)
        torch.testing.assert_close(actual(hidden), torch.full_like(hidden, 1.5))
        torch.testing.assert_close(expected(hidden), torch.full_like(hidden, 3))

    trained = build_model(TINY).eval()
    path = tmp_path / "checkpoint.pt"
    torch.save(trained.state_dict(), path)
    reloaded = build_model(TINY).eval()
    reloaded.load_state_dict(torch.load(path, weights_only=True))
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(trained(ids).logits, reloaded(ids).logits, rtol=0, atol=0)


def test_optimizer_partitions_model_and_matches_effective_update():
    model = build_model(TINY)
    optimizer = build_optimizer(model, config=replace(OPTIMIZER, fused_adamw=False), model_config=TINY)
    grouped = [id(param) for group in optimizer.param_groups for param in group["params"]]
    assert sorted(grouped) == sorted(id(param) for param in model.parameters())
    assert model.lm_head.weight is model.model.embed_tokens.weight
    muon = optimizer.optimizers[0]
    assert [group["adjust_lr_fn"] for group in muon.param_groups] == ["spectral_unclamped"]
    assert learning_rates(optimizer) == {
        "train/learning_rate/muon": OPTIMIZER.lr,
        "train/learning_rate/adamw": OPTIMIZER.lr * OPTIMIZER.adam_lr_multiplier,
    }
    assert all(group["weight_decay"] == 0 for group in optimizer.param_groups)

    candidates = [model.model.layers[0].mlp.gate_proj.weight,
                  model.model.layers[0].mlp.down_proj.weight]
    references = [
        torch.nn.Parameter(param.detach() * (1 - OPTIMIZER.weight_decay / TINY.d_model))
        for param in candidates
    ]
    for param, reference in zip(candidates, references, strict=True):
        param.grad = torch.randn_like(param)
        reference.grad = param.grad.clone()
    torch.optim.Muon(references, lr=OPTIMIZER.lr, momentum=OPTIMIZER.muon_beta,
                     adjust_lr_fn="spectral_unclamped", weight_decay=0.0).step()
    optimizer.step()
    for param, reference in zip(candidates, references, strict=True):
        torch.testing.assert_close(param, reference, atol=0, rtol=0)


def test_schedule_boundaries_and_resume_lr():
    model = build_model(TINY)
    optimizer = build_optimizer(model, config=replace(OPTIMIZER, fused_adamw=False), model_config=TINY)
    schedule = build_wsd_scheduler(optimizer, config=SCHEDULE, total_steps=TOTAL_STEPS)
    assert TOTAL_STEPS * TOKENS_PER_STEP == 29_999_890_432
    assert (schedule.warmup_steps, schedule.decay_steps, schedule.decay_start) == (114, 91_552, 137_329)
    for _ in range(113):
        schedule.step()
    peak = learning_rates(optimizer)
    assert abs(peak["train/learning_rate/muon"] - 0.0017) < 1e-12
    schedule.update = schedule.decay_start
    schedule._apply_lr()
    assert learning_rates(optimizer) == peak
    schedule.step()
    decayed = learning_rates(optimizer)
    assert 0 < decayed["train/learning_rate/muon"] < peak["train/learning_rate/muon"]
    resumed_optimizer = build_optimizer(
        build_model(TINY), config=replace(OPTIMIZER, fused_adamw=False), model_config=TINY,
    )
    resumed = build_wsd_scheduler(resumed_optimizer, config=SCHEDULE, total_steps=TOTAL_STEPS)
    resumed.load_state_dict(schedule.state_dict())
    assert learning_rates(resumed_optimizer) == decayed
    resumed.load_state_dict({"update": TOTAL_STEPS})
    assert all(rate == 0 for rate in learning_rates(resumed_optimizer).values())


def test_independent_decay_follows_wsd_factor_and_model_width():
    model = build_model(TINY)
    optimizer = build_optimizer(model, config=replace(OPTIMIZER, fused_adamw=False), model_config=TINY)
    parameters = [model.model.layers[0].mlp.gate_proj.weight, model.model.embed_tokens.weight]
    expected = []
    for group, param, decay_constant in zip(
        optimizer.param_groups, parameters, [OPTIMIZER.weight_decay, ADAM_DECAY_CONSTANT], strict=True,
    ):
        group["lr"] *= 0.5
        param.grad = torch.zeros_like(param)
        expected.append(param.detach() * (1 - 0.5 * decay_constant / TINY.d_model))
    optimizer.step()
    for param, target in zip(parameters, expected, strict=True):
        torch.testing.assert_close(param, target, rtol=0, atol=0)


def test_legacy_factory_preserves_existing_checkpoint_group_order():
    optimizer = build_legacy_optimizer(build_model(TINY), config=replace(OPTIMIZER, fused_adamw=False))
    assert [group["label"] for group in optimizer.param_groups] == [
        "muon_main", "muon_main", "muon_down", "adamw",
    ]
    assert [group["adjust_lr_fn"] for group in optimizer.optimizers[0].param_groups] == ["original"] * 3


def _scatter_worker(rank, store):
    from datetime import timedelta

    import pytest
    import torch.distributed as dist

    from scripts import train_dclm_150m as run
    from upwash.core.runtime import Runtime

    run.WORLD_SIZE = 2
    run.GLOBAL_BATCH = 4
    run.SEQ_LEN = 3
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    source = iter([(np.arange(16, dtype=np.int32).reshape(4, 4), (1, 2, 3))])
    batches = run.DistributedBatches(Runtime(rank, 2, "cpu"), source, trace=True)
    try:
        [(inputs, targets)] = list(batches.take(1))
        local = torch.arange(rank * 8, (rank + 1) * 8).reshape(2, 4)
        torch.testing.assert_close(inputs, local[:, :-1])
        torch.testing.assert_close(targets, local[:, 1:])
        if rank == 0:
            assert batches.cursor == (1, 2, 3)
        with pytest.raises(RuntimeError, match="next complete batch"):
            list(batches.take(1))
    finally:
        batches.close()
        dist.destroy_process_group()


def test_rank_scatter_preserves_distinct_windows_and_propagates_exhaustion(tmp_path):
    torch.multiprocessing.spawn(_scatter_worker, args=((tmp_path / "store").as_uri(),),
                                nprocs=2, join=True)


def test_paloma_validation_selection_and_both_decontamination_splits():
    import pyarrow as pa

    from scripts.train_dclm_150m import paloma_data, paloma_texts, validation_texts

    validation = "This validation document has enough words to be included in the decontamination index"
    test = "This test document also contains sufficient words to enter the exact decontamination index"
    train = "This train document has enough words too but belongs to a different split"

    class Dataset:
        def to_batches(self, *, columns, batch_size):
            assert columns == ["_hf_split", "text"]
            return [pa.record_batch([["validation", "test", "train"], [validation, test, train]],
                                    names=columns)]

    index, selected = paloma_data(Dataset())
    assert selected == validation_texts(paloma_texts(Dataset())) == [validation]
    assert index.is_contaminated(validation)
    assert index.is_contaminated(test)
    assert not index.is_contaminated(train)


def test_legacy_resume_runs_validation_once_per_saved_checkpoint(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from scripts import train_dclm_150m as run

    (tmp_path / "config.json").write_text("{}")
    events = []
    experiment = run.DCLMRun(SimpleNamespace(
        stop_after=run.TOTAL_STEPS, attention="upwash_fa3", run_dir=tmp_path, resume=True,
    ))
    experiment.runtime = SimpleNamespace(is_main=True, device="cpu")
    experiment.model = object()
    experiment.trainer = object()
    experiment.stream = object()
    experiment.tokenizer = object()
    experiment.validation = ["held-out text"]
    monkeypatch.setattr(run, "save_checkpoint", lambda *args, **kwargs: events.append("save"))
    monkeypatch.setattr(run, "evaluate", lambda *args: events.append("eval") or {"eval/bpb": 1.0})
    monkeypatch.setattr(run.dist, "barrier", lambda: None)

    for step in (4999, 5000, 5001, 10000):
        events.clear()
        result = experiment.after_step(run.TrainingProgress(step, step * run.TOKENS_PER_STEP))
        if step in (5000, 10000):
            assert events == ["save", "eval"]
            assert result == {"eval/bpb": 1.0}
        else:
            assert events == []
            assert result is None


def test_prepacked_lance_batches_keep_order_and_resume_by_window(tmp_path):
    from scripts import train_dclm_150m as runner
    from upwash.core.lance_windows import LanceWindows, write_windows

    path = tmp_path / "input.lance"
    rows = np.arange(45, dtype=np.uint32).reshape(9, 5)
    write_windows(path, rows, seq_len=4)
    pool = LanceWindows(path, version=1)

    stream = runner.lance_batches(pool, cursor=(0, 0, 0), batch_size=2)
    first, cursor = next(stream)
    assert first.dtype == np.int32
    assert cursor == (0, 2, 0)
    np.testing.assert_array_equal(first, rows[:2])
    remaining = list(runner.lance_batches(pool, cursor=cursor, batch_size=2))
    np.testing.assert_array_equal(np.concatenate([batch for batch, _ in remaining]), rows[2:8])
    assert remaining[-1][1] == (0, 8, 0)


def test_packed_run_uses_one_pass_as_the_flock_and_schedule_horizon(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from scripts import train_dclm_150m as runner

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "dataset": "filled-5b", "target_tokens": 5_000_000_000,
        "window_count": 1_220_703, "seq_len": 4096, "tail_tokens": 512,
        "tokenizer": {"repo": runner.TOKENIZER, "revision": runner.TOKENIZER_REV,
                      "bos": runner.BOS, "eos": runner.EOS},
        "tokens_sha256": "a" * 64,
    }))
    run = runner.PackedLanceRun(SimpleNamespace(
        packed_lance=manifest, run_dir=tmp_path, resume=False, stop_after=None, attention="sdpa",
    ))
    assert run.config["planned_steps"] == run.limit == 38_146
    assert run.config["planned_tokens"] == 4_999_872_512
    assert run.config["dataset"][1] == 1
    assert run.config["eval_policy"] == runner.POLICY

    def train(config, *, hooks):
        assert hooks.schedule_steps == 38_146
        assert config.schedule == runner.SCHEDULE
        assert config.training.optimizer == runner.OPTIMIZER
        return SimpleNamespace(state=SimpleNamespace(global_step=38_146))

    monkeypatch.setattr(runner, "train", train)
    run.runtime = SimpleNamespace(is_main=True)
    (tmp_path / "flock-eval").mkdir()
    run.checkpoint.touch()
    run.run()
    assert (tmp_path / "final.pt").samefile(run.checkpoint)
    assert json.loads((tmp_path / "flock-eval" / "training-done.json").read_text()) == {
        "step": 38_146, "tokens": 4_999_872_512,
    }


def test_packed_model_sizes_compute_adam_lr_from_torch_muon_projection():
    import pytest

    from scripts import train_dclm_150m as runner

    for size, count, gate in (
        ("150m", 149_825_280, 0.004),
        ("300m", 298_273_792, 0.0045),
        ("500m", 498_731_520, 0.002 * np.sqrt(4672 / 1536)),
        ("750m", 745_749_760, 0.002 * np.sqrt(5888 / 1792)),
    ):
        config = runner.MODEL_SIZES[size]
        assert config.num_parameters() == count
        assert runner.muon_reference_lr(0.002, config, "q_proj") == pytest.approx(0.002)
        assert runner.muon_reference_lr(0.002, config, "k_proj") == pytest.approx(0.001)
        assert runner.muon_reference_lr(0.002, config, "gate_proj") == pytest.approx(gate)

    model = build_model(TINY)
    setup = replace(OPTIMIZER, lr=0.002)
    peak_lr = 1.6 * runner.muon_reference_lr(setup.lr, TINY, "gate_proj")
    muon, adam = runner.build_optimizer(model, config=setup, model_config=TINY, adam_lr=peak_lr).optimizers
    assert muon.param_groups[0]["lr"] == 0.002
    assert muon.param_groups[0]["adjust_lr_fn"] == "spectral_unclamped"
    assert adam.param_groups[0]["lr"] == pytest.approx(1.6 * 0.002 * np.sqrt(TINY.d_ff / TINY.d_model))


def test_packed_30b_transfers_mup_adamw_peak_across_widths(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import pytest

    from scripts import train_dclm_150m as runner

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "dataset": "filled-30b", "target_tokens": 30_000_000_000,
        "window_count": 7_324_218, "seq_len": 4096, "tail_tokens": 3072,
        "tokenizer": {"repo": runner.TOKENIZER, "revision": runner.TOKENIZER_REV,
                      "bos": runner.BOS, "eos": runner.EOS},
        "tokens_sha256": "a" * 64,
    }))
    for size, width in (("150m", 768), ("300m", 1024), ("500m", 1536), ("750m", 1792)):
        run = runner.PackedLanceRun(SimpleNamespace(
            packed_lance=manifest, run_dir=tmp_path, resume=False, stop_after=None,
            attention="sdpa", model_size=size, muon_lr=0.002,
        ))
        assert run.config["planned_tokens"] == 29_999_890_432
        assert run.config["model_size"] == size
        assert run.config["adamw_mup"]["lr_width_exponent"] == 0
        assert run.config["adamw_mup"]["peak_lr"] == pytest.approx(0.0032)

        def train(config, *, hooks):
            assert hooks.schedule_steps == 228_881
            assert config.model.d_model == width
            optim = hooks.build_optimizer(build_model(TINY), config=config.training.optimizer)
            muon, adam = optim.optimizers
            assert muon.param_groups[0]["lr"] == 0.002
            assert muon.param_groups[0]["independent_weight_decay"] == pytest.approx(0.0175 / width)
            assert adam.param_groups[0]["lr"] == pytest.approx(0.0032)
            return SimpleNamespace(state=SimpleNamespace(global_step=228_881))

        monkeypatch.setattr(runner, "train", train)
        run.runtime = SimpleNamespace(is_main=False)
        run.run()



def test_fa3_migration_only_allows_explicit_backend_and_torch_changes():
    import pytest

    from scripts.train_dclm_150m import validate_resume_config

    saved = {"attention": "flash_attention_4", "torch": "2.15", "world_size": 8}
    requested = {**saved, "attention": "upwash_fa3", "torch": "2.14"}
    validate_resume_config(saved, saved)
    validate_resume_config(saved, requested, migrate_to_fa3=True)
    with pytest.raises(ValueError, match="Checkpoint configuration differs"):
        validate_resume_config(saved, requested)
    with pytest.raises(ValueError, match="Checkpoint configuration differs"):
        validate_resume_config(saved, {**requested, "world_size": 4}, migrate_to_fa3=True)
    with pytest.raises(ValueError, match="Checkpoint configuration differs"):
        validate_resume_config(requested, saved, migrate_to_fa3=True)


def test_20b_fork_restores_shared_step_and_uses_separate_schedules(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import pytest

    from scripts import train_dclm_150m as runner

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "dataset": "filled-30b", "target_tokens": 30_000_000_000,
        "window_count": 7_324_218, "seq_len": 4096, "tail_tokens": 3072,
        "tokenizer": {"repo": runner.TOKENIZER, "revision": runner.TOKENIZER_REV,
                      "bos": runner.BOS, "eos": runner.EOS},
        "tokens_sha256": "a" * 64,
    }))
    options = dict(packed_lance=manifest, resume=False, stop_after=None,
                   attention="sdpa", max_train_tokens=20_000_000_000, muon_lr=0.002)
    parent = runner.PackedLanceRun(SimpleNamespace(**options, run_dir=tmp_path / "parent"))
    fixed = runner.PackedLanceRun(SimpleNamespace(
        **options, run_dir=tmp_path / "fixed", fork_from=parent.args.run_dir, hold_lr=True,
    ))
    assert parent.schedule_steps == fixed.schedule_steps == 152_587
    assert fixed.config["planned_tokens"] == 19_999_883_264
    assert fixed.config["fork"]["step"] == 91_553
    checkpoint = {
        "config": parent.config, "step": 91_553, "tokens": 12_000_034_816,
        "cursor": (0, 91_553 * runner.GLOBAL_BATCH, 0), "scheduler": {"update": 91_554},
    }
    monkeypatch.setattr(runner.torch, "load", lambda path, **kwargs: checkpoint)
    stream = SimpleNamespace(take=lambda remaining: remaining, close=lambda: None)
    monkeypatch.setattr(runner, "DistributedBatches", lambda *args, **kwargs: stream)
    runtime = SimpleNamespace(world_size=8, is_main=False)
    with fixed.batches(runtime) as remaining:
        assert remaining == 61_034
        assert fixed.progress.step == 91_553
    checkpoint["scheduler"]["update"] = 91_553
    with pytest.raises(ValueError, match="WSD boundary"), fixed.batches(runtime):
        pass

    optimizer = build_optimizer(
        build_model(TINY), config=replace(OPTIMIZER, fused_adamw=False), model_config=TINY,
    )
    fixed_scheduler = build_wsd_scheduler(optimizer, config=fixed.lr_schedule, total_steps=fixed.schedule_steps)
    normal_scheduler = build_wsd_scheduler(
        runner.CombinedOptimizer([]), config=parent.lr_schedule, total_steps=parent.schedule_steps,
    )
    fixed_scheduler.load_state_dict({"update": 100_000})
    assert optimizer.param_groups[0]["lr"] == OPTIMIZER.lr
    factor = normal_scheduler.factor_at(fixed_scheduler.update)
    assert 0 < factor < 1
    optimizer.weight_decay_factor = lambda: factor
    param = optimizer.param_groups[0]["params"][0]
    param.grad = torch.zeros_like(param)
    expected = param.detach() * (1 - factor * OPTIMIZER.weight_decay / TINY.d_model)
    optimizer.step()
    torch.testing.assert_close(param, expected, rtol=0, atol=0)
    assert fixed_scheduler.factor_at(152_587) == 1
    assert normal_scheduler.factor_at(152_587) == 0


def test_replay_placements_share_only_previously_seen_batches():
    from scripts.filled_30b_replay import ReplayPlan, TREATMENTS

    first_last = ((10, 38_140), (25, 22_888), (22_889, 38_142), (34_333, 38_146))
    for treatment, bounds in zip(TREATMENTS[1:], first_last, strict=True):
        plan = ReplayPlan(treatment, 38_146, 19, 22_888)
        assert len(plan.replay_steps) == 3814
        assert (plan.replay_steps[0], plan.replay_steps[-1]) == bounds
        seen = set()
        repeats = []
        replay_steps = set(plan.replay_steps)
        for step in range(1, plan.steps + 1):
            batch = plan.source_batch(step)
            if step in replay_steps:
                assert batch in seen
                repeats.append(batch)
            else:
                assert batch == len(seen)
                seen.add(batch)
        assert repeats == list(range(4, 3814 * 5, 5))
        assert plan.token_counts(plan.steps, TOKENS_PER_STEP) == {
            "fresh_tokens": 4_499_963_904, "replay_tokens": 499_908_608,
        }


def test_replay_lance_batches_resume_by_logical_step(tmp_path):
    from scripts.filled_30b_replay import ReplayPlan
    from scripts.train_dclm_150m import replay_lance_batches
    from upwash.core.lance_windows import LanceWindows, write_windows

    path = tmp_path / "replay.lance"
    rows = np.arange(200, dtype=np.uint32).reshape(40, 5)
    write_windows(path, rows, seq_len=4)
    pool = LanceWindows(path, version=1)
    plan = ReplayPlan("t1", 20, 0, 12)
    full = list(replay_lance_batches(pool, cursor=(0, 0, 0), plan=plan, batch_size=2))
    assert len(full) == 20
    np.testing.assert_array_equal(full[9][0], rows[8:10])
    np.testing.assert_array_equal(full[19][0], rows[18:20])
    resumed = list(replay_lance_batches(pool, cursor=full[8][1], plan=plan, batch_size=2))
    for (actual, cursor), (expected, expected_cursor) in zip(resumed, full[9:], strict=True):
        np.testing.assert_array_equal(actual, expected)
        assert cursor == expected_cursor

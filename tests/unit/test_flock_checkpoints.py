import json
from unittest.mock import Mock

import pytest
import torch

from scripts import flock_checkpoints as queue
from scripts.sync_dclm_flock import publish_eval_events


def saved(step, value=1):
    return {
        "step": step,
        "tokens": step * 2,
        "config": {"model": {"n_layers": 1}, "planned_steps": 8, "tokens_per_step": 2},
        "model": {"weight": torch.tensor([value])},
    }


def test_each_checkpoint_has_a_distinct_immutable_snapshot(tmp_path):
    queue.enqueue(tmp_path, saved(2))
    queue.enqueue(tmp_path, saved(4))
    first = tmp_path / "flock-eval" / "step-000000002"
    original = first.joinpath("checkpoint.json").read_bytes()
    queue.enqueue(tmp_path, saved(2))
    assert first.joinpath("checkpoint.json").read_bytes() == original
    with pytest.raises(ValueError, match="disagrees"):
        queue.enqueue(tmp_path, saved(2, value=3))
    assert json.loads(original)["sha256"] == queue.digest(first / "weights.pt")
    assert queue.expected_steps(228881, 5000) == (*range(5000, 228881, 5000), 228881)
    assert len(queue.expected_steps(228881, 5000)) == 46


def test_evaluation_worker_retries_failed_cli_and_has_idempotent_results(tmp_path, monkeypatch):
    queue.enqueue(tmp_path, saved(2))
    root = tmp_path / "flock-eval"
    snapshot = root / "step-000000002"
    monkeypatch.setattr(queue, "export_hf", Mock())
    monkeypatch.setattr(queue, "summarize", lambda directory, manifest: {
        "step": manifest["step"], "tokens": manifest["tokens"],
        "checkpoint_sha256": manifest["sha256"], "macro_bpb": 1.25, "sources": {"paloma:c4_en": 1.25},
    })
    calls = []

    def cli(args, check):
        calls.append(args)
        output = queue.Path(args[-1])
        output.mkdir()
        if len(calls) == 1:
            raise queue.subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(queue.subprocess, "run", cli)
    with pytest.raises(queue.subprocess.CalledProcessError):
        queue.score_snapshot(snapshot)
    assert (snapshot / "weights.pt").is_file()
    assert not (snapshot / "score.json").exists()
    queue.score_snapshot(snapshot)
    queue.score_snapshot(snapshot)
    assert len(calls) == 2
    assert "--limit" not in calls[-1]
    assert not (snapshot / "weights.pt").exists()

    run = Mock()
    assert publish_eval_events(root, run, 0) == 2
    run.log.assert_called_once_with({
        "eval/global_step": 2, "eval/total_tokens": 4,
        "eval/paloma_test_macro_bpb": 1.25, "eval/paloma_test/c4_en_bpb": 1.25,
    })
    assert publish_eval_events(root, run, 2) == 2
    assert run.log.call_count == 1



def test_new_training_queues_periodic_checkpoint_without_local_eval(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts import train_dclm_150m as runner

    run = runner.DCLMRun(SimpleNamespace(
        run_dir=tmp_path, resume=False, stop_after=runner.TOTAL_STEPS, attention="sdpa",
    ))
    run.runtime = SimpleNamespace(is_main=True)
    run.model = run.trainer = run.stream = None
    save = Mock()
    local_eval = Mock(side_effect=AssertionError("New runs must use Flock Eval"))
    enqueue = Mock()
    monkeypatch.setattr(runner, "save_checkpoint", save)
    monkeypatch.setattr(runner, "evaluate", local_eval)
    monkeypatch.setattr(runner, "enqueue", enqueue)
    monkeypatch.setattr(runner.torch, "load", Mock(return_value=saved(5000)))
    for step in (4999, 5000, 5001):
        assert run.after_step(runner.TrainingProgress(step, step * runner.TOKENS_PER_STEP)) is None
    save.assert_called_once()
    enqueue.assert_called_once()
    local_eval.assert_not_called()


@pytest.mark.parametrize("planned_steps", [4, 6])
def test_oj_fields_only_publish_at_original_horizon(tmp_path, monkeypatch, planned_steps):
    from scripts import sync_dclm_flock as tracker

    directory = tmp_path / "flock-eval"
    directory.mkdir()
    for step in (2, 4):
        path = directory / f"step-{step:09d}"
        path.mkdir()
        queue.write(path / "score.json", {
            "step": step, "tokens": step * 2, "macro_bpb": 1.25,
            "sources": {"paloma:c4_en": 1.25},
        })
    queue.write(directory / "training-done.json", {"step": 4, "tokens": 8})
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps({"step": 4, "train/total_tokens_seen": 8}) + "\n",
    )
    checkpoint = tmp_path / "latest.pt"
    checkpoint.touch()
    (tmp_path / "final.pt").hardlink_to(checkpoint)
    monkeypatch.setattr(tracker, "job_state", lambda job: "COMPLETED")
    run = Mock(resumed=False)
    config = {"planned_steps": planned_steps, "planned_tokens": planned_steps * 2,
              "tokens_per_step": 2, "checkpoint_every": 2}
    history, summary = tracker.sync_official(tmp_path, run, config, 100, 101, -1)
    assert history == {2: (4, 1.25), 4: (8, 1.25)}
    if planned_steps == 4:
        assert summary == {"paloma_ppl": 1.25, "total_tokens": 8, "oj_total_tokens": 8}
        run.summary.update.assert_called_once_with(summary)
    else:
        assert summary == {}
        run.summary.update.assert_not_called()


def test_shared_allocation_worker_exits_after_scoring_training_completion(tmp_path, monkeypatch):
    from scripts import sync_dclm_flock as tracker

    queue.enqueue(tmp_path, saved(2))
    queue.enqueue(tmp_path, saved(4))
    directory = tmp_path / "flock-eval"
    queue.write(tmp_path / "config.json", {"checkpoint_every": 2})
    queue.write(directory / "training-done.json", {"step": 4, "tokens": 8})
    monkeypatch.setattr(tracker, "job_state", lambda job: "RUNNING")
    monkeypatch.setattr(queue.time, "sleep", Mock(side_effect=AssertionError("Worker did not exit")))
    score = Mock()
    monkeypatch.setattr(queue, "score_snapshot", score)

    queue.work(tmp_path, 100, in_allocation=True)

    assert {call.args[0].name for call in score.call_args_list} == {
        "step-000000002", "step-000000004",
    }


def test_full_report_checks_the_flock_task_pins_and_limits(tmp_path):
    from flock.eval.tasks.paloma import PALOMA

    report = {
        "tasks": [
            {
                "task": task.name, "limit": None, "num_docs": 1,
                "dataset": {key: getattr(task.dataset, key)
                            for key in ("repo", "revision", "subset", "split")},
            }
            for task in PALOMA.tasks
        ],
        "suites": [{"suite": suite.name, "score": 1.25 if suite.scored else None}
                   for suite in PALOMA.suites],
    }
    manifest = {"step": 2, "tokens": 4, "sha256": "digest"}
    queue.write(tmp_path / "results.json", report)
    score = queue.summarize(tmp_path, manifest)
    assert score["macro_bpb"] == 1.25
    assert len(score["sources"]) == 9

    task = report["tasks"][0]
    task["limit"] = 1
    queue.write(tmp_path / "results.json", report)
    with pytest.raises(ValueError, match="Unexpected dataset or limit"):
        queue.summarize(tmp_path, manifest)
    report["tasks"].pop()
    queue.write(tmp_path / "results.json", report)
    with pytest.raises(ValueError, match="Incomplete Paloma task results"):
        queue.summarize(tmp_path, manifest)


def test_fork_checkpoint_evaluation_begins_after_shared_prefix():
    steps = queue.expected_steps(152_587, 5000, after=91_553)
    assert steps == (*range(95_000, 152_587, 5000), 152_587)
    assert len(steps) == 13


def test_replay_summary_discounts_repeats_and_publishes_paloma_bpb(tmp_path, monkeypatch):
    from scripts import sync_dclm_flock as tracker

    queue_root = tmp_path / "flock-eval"
    snapshot = queue_root / "step-000000002"
    snapshot.mkdir(parents=True)
    queue.write(snapshot / "score.json", {
        "step": 2, "tokens": 8, "macro_bpb": 1.2, "sources": {"paloma:c4_en": 1.2},
    })
    queue.write(queue_root / "training-done.json", {
        "step": 2, "tokens": 8, "fresh_tokens": 4, "replay_tokens": 4,
    })
    (tmp_path / "metrics.jsonl").write_text('{"step": 2}\n')
    (tmp_path / "latest.pt").touch()
    (tmp_path / "final.pt").hardlink_to(tmp_path / "latest.pt")
    monkeypatch.setattr(tracker, "job_state", lambda job: "COMPLETED")
    config = {"planned_steps": 2, "planned_tokens": 8, "tokens_per_step": 4,
              "checkpoint_every": 2, "replay": {"fresh_tokens": 4, "replay_tokens": 4}}
    _, summary = tracker.sync_official(tmp_path, Mock(resumed=False), config, 100, 101, -1)
    assert summary == {"paloma_ppl": 1.2, "paloma_bpb": 1.2, "total_tokens": 8,
                       "oj_total_tokens": 4, "replay_tokens": 4}
    assert queue.expected_steps(38_146, 5000, extra=(22_888, 34_332)) == (
        5000, 10000, 15000, 20000, 22888, 25000, 30000, 34332, 35000, 38146,
    )

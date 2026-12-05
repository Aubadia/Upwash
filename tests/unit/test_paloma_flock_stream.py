import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.filled_30b_replay import ReplayPlan
from scripts.paloma_flock_stream import (
    FlockBatches, ReplayBatches, captured_replay_batches, open_sources, read_hashes, valid_cursor,
)
from scripts.paloma_flock_study import LONG, PROXY, SUITES, draw, feasible, paired_comparison


def reader(*documents):
    def read(fragment, start):
        for row, document in enumerate(documents[start:], start):
            key = hashlib.blake2b(bytes(document), digest_size=16).digest()
            yield (fragment, row), key, np.asarray(document, dtype=np.int32)

    return read


def test_stream_resume_and_fork_keep_the_next_batch(tmp_path):
    sources = [reader([1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]),
               reader([1, 2, 3, 4, 5, 6], [13, 14, 15, 16, 17, 18], [19, 20, 21, 22])]
    journal = tmp_path / "parent.bin"
    stream = FlockBatches(sources, [4, 4], None, journal, seq_len=4)
    first, checkpoint = next(stream)
    second, later = next(stream)
    assert first[:, 1:].ravel().tolist() == [1, 2, 3, 4, 13, 14, 15, 16]
    assert second[:, 1:].ravel().tolist() == [17, 18, 19, 20, 5, 6, 7, 8]
    assert first[-1, -1] == second[0, 0]
    assert valid_cursor(checkpoint, 1, 8, [4, 4])
    assert not valid_cursor(checkpoint, 1, 8, [5, 3])
    assert checkpoint["seen"] == 2 and later["seen"] == 4

    # Prefetched documents may exist in RAM before the earlier checkpoint commits.
    stream.commit(checkpoint)
    assert len(read_hashes(journal)) == 2
    restored = FlockBatches(sources, [4, 4], checkpoint, journal, seq_len=4)
    resumed, cursor = next(restored)
    np.testing.assert_array_equal(resumed, second)
    assert cursor == later
    restored.commit(cursor)
    assert len(read_hashes(journal)) == 4

    branch_journal = tmp_path / "branch.bin"
    branch = FlockBatches(sources, [4, 4], checkpoint, branch_journal, parent=journal, seq_len=4)
    branched, cursor = next(branch)
    np.testing.assert_array_equal(branched, second)
    assert cursor == later
    branch.commit(cursor)
    assert branch_journal.read_bytes() == journal.read_bytes()


def test_stream_detects_exhausted_source(tmp_path):
    batches = FlockBatches([reader([1, 2, 3])], [4], None, tmp_path / "journal.bin", seq_len=4)
    with pytest.raises(ValueError, match="exhausted at global batch 0"):
        next(batches)


def test_t4_stream_resume_keeps_fresh_cursor_and_repeats_the_cached_windows(tmp_path):
    class Fresh:
        quotas = [8]
        seq_len = 4

        def __init__(self, step):
            self.step = step

        def __next__(self):
            self.step += 1
            return np.full((2, 5), self.step, dtype=np.int32), {"batch": self.step}

        def commit(self, cursor):
            assert cursor["batch"] <= self.step

    cache = tmp_path / "replay.bin"
    trunk = ReplayBatches(Fresh(0), cache, step=0, capture=12)
    for _ in range(60):
        _, cursor = next(trunk)
    trunk.commit(cursor)

    plan = ReplayPlan("t4", 100, 8, 60)
    branch = ReplayBatches(Fresh(60), cache, step=60, cursor=cursor, plan=plan)
    for expected in range(61, 91):
        data, cursor = next(branch)
        assert data[0, 0] == expected and cursor == {"batch": expected}
    for expected in (5, 10, 15, 20, 25):
        data, cursor = next(branch)
        assert data[0, 0] == expected and cursor == {"batch": 90}
    branch.commit(cursor)

    resumed = ReplayBatches(Fresh(90), cache, step=95, cursor=cursor, plan=plan)
    for expected in (30, 35, 40, 45, 50):
        data, cursor = next(resumed)
        assert data[0, 0] == expected and cursor == {"batch": 90}
    with pytest.raises(StopIteration):
        next(resumed)

    extended_cache = tmp_path / "extended-replay.bin"
    old_bytes = cache.read_bytes()
    extended_cache.write_bytes(old_bytes)
    extension = ReplayBatches(Fresh(72), extended_cache, step=72, capture=13, capture_start=72, capture_prefix=12)
    for _ in range(6):
        _, cursor = next(extension)
    extension.commit(cursor)
    assert extended_cache.read_bytes().startswith(old_bytes)
    capture_config = {"stream_replay_capture": 13, "stream_replay_start": 72, "stream_replay_prefix": 12}
    assert captured_replay_batches(capture_config, 76) == 12
    assert captured_replay_batches(capture_config, 78) == 13
    longer = ReplayPlan("t4", 130, 8, 78)
    tail = ReplayBatches(Fresh(117), extended_cache, step=129, cursor={"batch": 117}, plan=longer)
    data, cursor = next(tail)
    assert data[0, 0] == 77 and cursor == {"batch": 117}


@pytest.mark.parametrize("status", [502, 403])
def test_source_setup_retries_only_transient_http_errors(monkeypatch, status):
    import lance
    from flock.hub import s3

    from scripts import paloma_flock_stream

    calls = []

    def credentials(*, org, read_only):
        calls.append((org, read_only))
        if len(calls) == 1:
            raise s3.S3Error("Flock source setup failed", status=status)
        return SimpleNamespace(storage_options=lambda: {"aws_region": "example"})

    def opening(uri, *, version, storage_options):
        assert storage_options == {"aws_region": "example", "timeout": "90s"}
        assert uri == "s3://flock-datasets/example" and version == 1
        return "table"

    monkeypatch.setattr(s3, "credentials", credentials)
    monkeypatch.setattr(lance, "dataset", opening)
    monkeypatch.setattr(paloma_flock_stream.time, "sleep", lambda _: None)
    monkeypatch.setenv("LANCE_IO_THREADS", "8")
    pins = [("s3://flock-datasets/example", 1)]
    if status == 502:
        assert open_sources(pins) == ("table",)
        assert calls == [(paloma_flock_stream.ORG, True)] * 2
    else:
        with pytest.raises(s3.S3Error, match="setup failed"):
            open_sources(pins)
        assert calls == [(paloma_flock_stream.ORG, True)]


def test_swarm_has_32_feasible_draws_with_four_held_out():
    caps = [2_462_415_401_253, 1_002_514_815_742, 76_720_973_249, 1_452_367_699,
            3_557_096_242, 7_889_736_587, 53_531_284_958, 96_419_407_255]
    rows = draw(caps)
    assert [row["id"] for row in rows] == [f"p{i:02d}" for i in range(32)]
    assert [row["id"] for row in rows if row["held_out"]] == ["p28", "p29", "p30", "p31"]
    assert len({tuple(row["weights"]) for row in rows}) == 32
    assert all(feasible(row["weights"], caps, PROXY) for row in rows)
    assert feasible(rows[0]["weights"], caps, LONG)
    assert rows == draw(caps)


def test_paired_comparison_requires_signed_gain_on_both_folds():
    def score(fold, bpb):
        return {"fold": fold, "macro_bpb": bpb,
                "documents": [{"suite": suite, "domain": "test", "id": suite, "bytes": 100, "bits": 100 * bpb}
                              for suite in SUITES]}

    a = [score("a", 1.15), score("a", 1.12)]
    b = [score("b", 1.17), score("b", 1.15)]
    result = paired_comparison(a, b)
    assert result["verdict"] == "candidate"
    assert result["delta_b_quantile_90"] == pytest.approx(-0.02)
    assert paired_comparison(a[::-1], b)["verdict"] == "inconclusive"
    assert paired_comparison(a, [b[0], score("b", 1.165)])["verdict"] == "inconclusive"
    assert paired_comparison(a[::-1], b[::-1])["verdict"] == "original"

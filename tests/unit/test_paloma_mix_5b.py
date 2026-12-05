
import numpy as np

from scripts import paloma_mix_5b as mix


def test_reference_quotas_count_every_token():
    budgets = mix.allocate(5_000_000_000, mix.WEIGHTS)
    assert sum(budgets.values()) == 5_000_000_000
    assert budgets["ptb"] == 7_998_400
    assert budgets["m2d2-s2orc"] == 1_348_730_254
    assert budgets["4chan"] == 80_983_803
    expanded = mix.allocate(30_000_000_000, mix.WEIGHTS)
    assert sum(expanded.values()) == 30_000_000_000
    assert expanded["ptb"] == 47_990_402
    assert divmod(sum(expanded.values()), mix.SEQ_LEN) == (7_324_218, 3_072)
    assert mix.allocate(2, {"first": 1, "second": 1, "third": 1}) == {
        "first": 1, "second": 1, "third": 0,
    }


def test_native_budget_excludes_zeros_and_scales_to_bottleneck():
    weights = {"code": 3, "github": 1, "news": 2, "empty": 10}
    caps = {"code": 18, "github": 3, "news": 50, "empty": 0}
    assert mix.native_targets(100, weights, caps) == {"code": 9, "github": 3, "news": 6}
    assert mix.native_targets(8, weights, caps) == {"code": 4, "github": 1, "news": 3}


def test_native_budget_can_expand_uncensored_sources_for_remaining_mix():
    assert mix.native_targets(16, {"a": 2, "b": 1, "missing": 4},
                              {"a": None, "b": 4, "missing": 0}) == {"a": 8, "b": 4}


def test_packed_tail_counts_every_target_and_reuses_boundary():
    chunks = iter([np.arange(1, 4, dtype=np.uint32), np.arange(4, 12, dtype=np.uint32)])
    tail = []
    windows = list(mix.windows_and_tail(chunks, 4, tail, prefix=99))
    assert [row.tolist() for row in windows] == [[99, 1, 2, 3, 4], [4, 5, 6, 7, 8]]
    assert tail[0].tolist() == [8, 9, 10, 11]


def test_two_datasets_share_originals_and_exclude_duplicates(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace

    monkeypatch.setattr(mix, "SEQ_LEN", 4)
    monkeypatch.setattr(mix, "BATCH_ROWS", 1)
    names = {"a": "abdefgh", "b": "az", "empty": "", "proxy-b": "zxyz", "proxy-empty": "pq"}
    def feed(name):
        path = tmp_path / f"{name}.txt"
        path.write_text("".join(x + "\n" for x in names[name]))
        return {"kind": "local", "path": str(path), "fmt": "lines"}

    plan = {"a": ([feed("a")], []), "b": ([feed("b")], [feed("proxy-b")]),
            "empty": ([], [feed("proxy-empty")])}

    def encode(selector, batch):
        result = []
        for row in batch:
            text = row["text"]
            if text in "bd":
                time.sleep(0.01)
            length = 2 if text == "x" else 1
            result.append(mix.Encoded("candidate", mix.text_hash(text), "sample",
                                     np.full(length, ord(text), dtype=np.uint32)))
        return result

    def build_into(name):
        args = SimpleNamespace(output=tmp_path / name, tokens=10, ptb_train=None)
        return mix.build(args, encode, plan, {"a": 2, "b": 2, "empty": 1}, tuple(plan))

    assert build_into("first")
    assert build_into("second")
    for name in ("native-max", "filled-5b"):
        left, right = (json.loads((tmp_path / run / name / "manifest.json").read_text())
                       for run in ("first", "second"))
        assert left == right
    native = json.loads((tmp_path / "first" / "native-max" / "manifest.json").read_text())
    filled = json.loads((tmp_path / "first" / "filled-5b" / "manifest.json").read_text())
    assert native["quotas"] == {"a": 1, "b": 1}
    assert not native["uses_substitutes"]
    assert filled["quotas"] == {"a": 4, "b": 4, "empty": 2}
    assert filled["source_totals"]["b"]["original_tokens"] == 1
    assert filled["source_totals"]["b"]["substitute_tokens"] == 3
    assert filled["window_count"] == 2 and filled["tail_tokens"] == 2
    assert build_into("first")  # Existing materializations remain immutable.


def test_inventory_truncates_uncommitted_tokens_after_restart(tmp_path):
    row = mix.Encoded("candidate", mix.text_hash("a"), "", np.arange(3, dtype=np.uint32))
    inventory = mix.Inventory(tmp_path, {"plan": "test"})
    inventory.store("x", "native", 0, 0, 0, [row])
    inventory.db.close()
    path = tmp_path / "x.native.u32"
    with path.open("ab") as stream:
        stream.write(b"uncommitted")
    inventory = mix.Inventory(tmp_path, {"plan": "test"})
    assert path.stat().st_size == 12
    assert inventory.progress("x", "native", 0, 0) == (1, "open")
    inventory.store("y", "proxy", 0, 0, 0, [row])
    assert inventory.count("y", "proxy") == 0
    inventory.db.close()


def test_non_seekable_tar_and_tweet_readers(tmp_path):
    import io
    import json
    import tarfile

    from scripts import paloma_mix_sources as sources

    path = tmp_path / "example.tar.gz"
    data = (json.dumps({"posts": [{"com": "one<br>two"}]}) + "\n").encode()
    with tarfile.open(path, mode="w:gz") as archive:
        member = tarfile.TarInfo("records.json")
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))
    with path.open("rb") as file:
        rows = list(sources.tar_rows(file, path.name, "archive-json"))
    assert rows == [{"text": "one\ntwo", "metadata": {}}]
    fields = ['"id"', '"date"', '"user"', '0', '"region"', '"actual text"', '0.9', '0', '0', '0.1']
    raw = ("\t".join(fields) + "\n").encode()
    assert list(sources.member_rows(io.BytesIO(raw), "twitteraae_all", "tweets")) == [
        {"text": "actual text"},
    ]
    assert list(sources.member_rows(io.BytesIO(raw), "twitteraae_all_aa", "tweets")) == []


def test_transfer_retry_resumes_from_the_committed_row(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(mix, "BATCH_ROWS", 1)
    monkeypatch.setattr(mix, "SEQ_LEN", 4)
    monkeypatch.setattr(mix.time, "sleep", lambda _: None)
    attempts = []

    def read_rows(unit, offset, scratch):
        attempts.append(offset)
        for i in range(offset, 8):
            if offset == 0 and i == 4:
                raise ConnectionError("test transport lost")
            yield {"text": str(i)}

    def encoder(selector, batch):
        return [mix.Encoded("candidate", mix.text_hash(row["text"]), "",
                            np.asarray([int(row["text"])], dtype=np.uint32))
                for row in batch]

    monkeypatch.setattr(mix.sources, "rows", read_rows)
    path = tmp_path / "source.txt"
    path.touch()
    plan = {"one": ([{"kind": "local", "path": str(path), "fmt": "lines"}], [])}
    args = SimpleNamespace(output=tmp_path / "out", tokens=8, ptb_train=None)
    assert mix.build(args, encoder, plan, {"one": 1}, ("one",))
    assert attempts == [0, 4]
    assert not (args.output / "filled-5b").exists()
    assert list(np.load(args.output / "native-max" / "tail.npy")) == [7]


def test_inventory_reuses_spools_when_an_untouched_source_is_added(tmp_path):
    import pytest

    old = {"plan": {"used": ([{"repo": "a"}], []), "missing": ([], [])}, "budget": 10}
    new = {"plan": {**old["plan"], "missing": ([{"repo": "b"}], [])}, "budget": 10}
    row = mix.Encoded("candidate", mix.text_hash("a"), "", np.arange(3, dtype=np.uint32))
    inventory = mix.Inventory(tmp_path, old)
    inventory.store("used", "native", 0, 0, 0, [row])
    inventory.db.close()

    inventory = mix.Inventory(tmp_path, new)
    assert inventory.count("used", "native") == 3
    assert inventory.progress("used", "native", 0, 0) == (1, "open")
    inventory.db.close()

    late = {"plan": {**new["plan"], "used": ([{"repo": "a"}, {"repo": "c"}], [])}, "budget": 10}
    with pytest.raises(ValueError, match="different build definition"):
        mix.Inventory(tmp_path, late)


def test_range_archive_verifies_and_reuses_current_block(monkeypatch):
    import io
    from scripts import paloma_mix_sources as sources

    content = b"abcdefghij"
    requests = []
    def request(url, byte_range):
        start, end = byte_range
        requests.append(byte_range)
        response = io.BytesIO(content[start:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(content)}"}
        return response

    monkeypatch.setattr(sources, "request", request)
    monkeypatch.setattr(sources.RemoteArchive, "block_size", 4)
    with io.BufferedReader(sources.RemoteArchive("https://example.org/data"), buffer_size=4) as archive:
        assert archive.read(5) == b"abcde"
        assert archive.seek(6) == 6
        assert archive.read(2) == b"gh"
        assert archive.seek(-2, io.SEEK_END) == 8
        assert archive.read() == b"ij"
    assert requests == [(0, 0), (0, 3), (4, 7), (8, 9)]


def test_social_archives_open_post_wrappers_and_wrapped_zip_offsets():
    import io
    import zipfile
    from scripts import paloma_mix_sources as sources

    assert list(sources.posting_rows({"post": {"body": "Gab post"}})) == [
        {"text": "Gab post", "metadata": {}},
    ]
    assert list(sources.posting_rows({"text_post": "Forum post"})) == [
        {"text": "Forum post", "metadata": {}},
    ]
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as writer:
        writer.writestr("ndjson/sample.ndjson", '{"body":"one"}\n')
    with zipfile.ZipFile(raw) as archive:
        entry = archive.infolist()[0]
        entry.header_offset += 1 << 32
        corrected = sources.manosphere_member(archive, raw, entry)
        assert corrected.header_offset == 0
        with archive.open(corrected) as member:
            assert member.read() == b'{"body":"one"}\n'


def test_maximum_allocation_accounts_for_rounded_quotas():
    weights = {"code": 3, "github": 1, "news": 2}
    capacities = {"code": 18, "github": 3, "news": None}
    assert mix.maximum_allocation(100, weights, capacities) == {"code": 11, "github": 3, "news": 7}
    assert mix.maximum_allocation(20, weights, capacities) == {"code": 10, "github": 3, "news": 7}
    assert mix.maximum_allocation(20, weights, {**capacities, "code": 0}) == dict.fromkeys(weights, 0)
    assert mix.maximum_allocation(20, {}, {}) == {}


def test_expansion_reuses_committed_rows_and_publishes_maximum_fill(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import pytest

    monkeypatch.setattr(mix, "SEQ_LEN", 4)
    monkeypatch.setattr(mix, "BATCH_ROWS", 1)
    cursors = []
    read_rows = mix.sources.rows

    def observe(unit, offset, scratch):
        cursors.append((unit["path"], offset))
        yield from read_rows(unit, offset, scratch)

    monkeypatch.setattr(mix.sources, "rows", observe)

    def feed(name, letters):
        path = tmp_path / name
        path.write_text("".join(letter + "\n" for letter in letters))
        return dict(kind="local", path=str(path), fmt="lines")

    a = feed("original-a", "abcdefghi")
    b = feed("original-b", "x")
    proxy = feed("substitute-b", "ajklmn")
    plan = {"a": ([a], []), "b": ([b], [proxy])}
    weights = {"a": 1, "b": 1}
    base = SimpleNamespace(output=tmp_path / "base", tokens=8, ptb_train=None)
    expansion = SimpleNamespace(output=tmp_path / "expansion", tokens=14, ptb_train=None,
                                inventory_from=base.output)

    def encoder(selector, batch):
        return [mix.Encoded("candidate", mix.text_hash(row["text"]), "",
                            np.asarray([ord(row["text"])], dtype=np.uint32))
                for row in batch]

    assert mix.build(base, encoder, plan, weights, tuple(weights))
    base_manifest = base.output / "filled-5b" / "manifest.json"
    before = base_manifest.read_bytes()
    cursors.clear()
    assert mix.build(expansion, encoder, plan, weights, tuple(weights))
    assert cursors == [(a["path"], 4), (proxy["path"], 4)]
    assert base_manifest.read_bytes() == before
    assert not (expansion.output / ".inventory").exists()

    def manifest(name):
        return json.loads((expansion.output / name / "manifest.json").read_text())

    native = manifest("native-max")
    filled = manifest("filled-max")
    assert native["quotas"] == {"a": 2, "b": 1}
    assert filled["quotas"] == {"a": 7, "b": 6}
    assert filled["source_totals"]["b"]["substitute_tokens"] == 5
    assert filled["requested_tokens"] == 14
    assert filled["shortages"] == {"b": 1}
    catalog = (expansion.output / "filled-max" / filled["source_catalog"]["directory"]).resolve()
    assert catalog == (base.output / ".inventory").resolve()
    assert all((catalog / name).is_file() for name in filled["source_catalog"]["sha256"])
    cursors.clear()
    assert mix.build(expansion, encoder, plan, weights, tuple(weights))
    assert cursors == []
    with pytest.raises(ValueError, match="build definition"):
        mix.build(expansion, encoder, {**plan, "b": ([b], [])}, weights, tuple(weights))


def test_publication_can_continue_reading_inventory_on_an_arrow_worker(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from itertools import chain
    from types import SimpleNamespace

    from upwash.core import lance_windows

    monkeypatch.setattr(mix, "SEQ_LEN", 4)
    write_windows = lance_windows.write_windows

    def write_from_worker(uri, windows, **kwargs):
        first = next(windows)
        with ThreadPoolExecutor(max_workers=1) as worker:
            rest = worker.submit(list, windows).result()
        return write_windows(uri, chain((first,), rest), **kwargs)

    monkeypatch.setattr(lance_windows, "write_windows", write_from_worker)
    plan = {}
    for slot in ("a", "b"):
        path = tmp_path / f"{slot}.txt"
        path.write_text(slot + "\n")
        plan[slot] = ([dict(kind="local", path=str(path), fmt="lines")], [])

    def encode(selector, batch):
        return [mix.Encoded("candidate", mix.text_hash(row["text"]), "",
                            np.full(8, ord(row["text"]), dtype=mix.DTYPE)) for row in batch]

    args = SimpleNamespace(output=tmp_path / "out", tokens=16, ptb_train=None)
    assert mix.build(args, encode, plan, dict(a=1, b=1), tuple(plan))
    windows = lance_windows.LanceWindowDataset(args.output / "native-max" / "windows.lance")
    assert [window[1].tolist() for window in windows] == [[ord(slot)] * 4 for slot in "aabb"]


def _encode_parallel_fixture(selector, rows):
    return [
        mix.Encoded("candidate", mix.text_hash(row["text"]), "",
                    np.asarray([ord(row["text"])], dtype=mix.DTYPE))
        for row in rows
    ]


def test_parallel_shards_resume_with_ordered_deduplicated_commits(tmp_path, monkeypatch):
    import gzip
    import hashlib
    import json
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.setattr(mix, "BATCH_ROWS", 1)
    items = []
    for i, data in enumerate(("abc", "bde", "fgh")):
        path = tmp_path / f"{i}.json.gz"
        with gzip.open(path, "wt") as stream:
            for ch in data:
                stream.write(json.dumps({"text": ch}) + "\n")
        items.append(dict(path=str(path), fmt="json", selector=""))
    plan = {"slot": ([dict(kind="fixture")], [])}
    monkeypatch.setattr(mix.sources, "units", lambda feed: items)
    digests = []
    for name, first_target in (("whole", 8), ("resumed", 4)):
        directory = tmp_path / name
        directory.mkdir()
        inventory = mix.Inventory(directory, {"plan": "fixture"})
        with ThreadPoolExecutor(max_workers=1) as executor:
            assert not mix.collect(inventory, plan, "slot", "native", first_target, executor,
                                   _encode_parallel_fixture, directory, source_workers=3)
            if first_target != 8:
                inventory.db.close()
                inventory = mix.Inventory(directory, {"plan": "fixture"})
                assert not mix.collect(inventory, plan, "slot", "native", 8, executor,
                                       _encode_parallel_fixture, directory, source_workers=3)
        data = (directory / "slot.native.u32").read_bytes()
        assert bytes(np.frombuffer(data, dtype=mix.DTYPE).tolist()) == b"abfdgceh"
        digests.append(hashlib.sha256(data).hexdigest())
        inventory.db.close()
    assert digests[0] == digests[1]


def _encode_after_peer(barrier, selector, rows):
    barrier.wait(timeout=30)
    return _encode_parallel_fixture(selector, rows)


def test_parallel_sources_overlap_and_share_document_claims(tmp_path):
    from functools import partial
    from multiprocessing import get_context

    plan = {}
    for slot, text in {"a": "xab", "b": "xcd"}.items():
        path = tmp_path / f"{slot}.txt"
        path.write_text("\n".join(text) + "\n")
        plan[slot] = ([dict(kind="local", path=str(path), fmt="lines")], [])
    inventory = mix.Inventory(tmp_path, {"plan": plan})
    barrier = get_context("spawn").Barrier(2)
    encoder = partial(_encode_after_peer, barrier)
    try:
        mix.collect_sources(inventory, plan, "native", {"a": 2, "b": 2}, encoder,
                            tmp_path, parallel=2, source_workers=2)
        assert [inventory.progress(slot, "native", 0, 0) for slot in plan] == [(3, "open")] * 2
        pools = {slot: np.fromfile(tmp_path / f"{slot}.native.u32", dtype=mix.DTYPE).tolist()
                 for slot in plan}
        assert [inventory.count(slot, "native") for slot in plan] == [len(pool) for pool in pools.values()]
        assert [chr(token) for token in pools["a"] if token != ord("x")] == list("ab")
        assert [chr(token) for token in pools["b"] if token != ord("x")] == list("cd")
        assert sum(pool.count(ord("x")) for pool in pools.values()) == 1
    finally:
        inventory.db.close()


def test_hash_snapshot_preserves_deduplication_and_resume(tmp_path):
    from contextlib import closing
    import sqlite3
    from types import SimpleNamespace

    from scripts import paloma_hash_snapshot as hashes

    class Tokenizer:
        def __init__(self):
            self.texts = []

        def encode_batch(self, texts, *, add_special_tokens):
            self.texts.extend(texts)
            return [SimpleNamespace(ids=[ord(text)]) for text in texts]

    identity = {"plan": "fixture"}
    expected = None
    for mode in ("baseline", "snapshot"):
        folder = tmp_path / mode
        folder.mkdir()
        inventory = mix.Inventory(folder, identity)
        encoder = mix.Encoder(Tokenizer(), SimpleNamespace(is_contaminated=lambda text: text == "z"), set(), {})

        def encode(text):
            return encoder("", [{"text": char} for char in text])

        inventory.store("native", "native", 0, 0, 0, encode("xa"))
        path = folder / hashes.ACTIVE
        if mode == "snapshot":
            database = folder / "inventory.sqlite"
            assert hashes.export_snapshot(database, path, page_rows=1) == 2
            assert hashes.matches_inventory(path, database, inventory.db)
            foreign = tmp_path / "baseline" / "inventory.sqlite"
            with closing(sqlite3.connect(foreign)) as connection:
                assert not hashes.matches_inventory(path, foreign, connection)
            encoder.duplicate_hashes = path
        inventory.store("native", "native", 0, 0, 2, encode("y"))
        encoder.tokenizer.texts.clear()
        inventory.store("c4", "proxy", 0, 3, 0, encode("xyzb"))
        assert encoder.tokenizer.texts == list("xyb" if mode == "baseline" else "yb")
        inventory.db.close()
        inventory = mix.Inventory(folder, identity)
        assert inventory.progress("c4", "proxy", 0, 3) == (4, "open")
        inventory.store("c4", "proxy", 0, 3, 4, encode("acb"))
        assert inventory.progress("c4", "proxy", 0, 3) == (7, "open")
        assert dict(inventory.db.execute("SELECT status,count FROM stats WHERE slot='c4'")) == {
            "contaminated": 1, "duplicate": 4, "kept": 2,
        }
        output = (folder / "c4.proxy.u32").read_bytes()
        if mode == "baseline":
            expected = output
        else:
            assert output == expected
        inventory.db.close()


def test_c4_domain_proxy_uses_the_snapshot_only_for_the_host_feed(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    import json
    from types import SimpleNamespace

    from scripts import paloma_hash_snapshot as hashes

    texts = {char: " ".join([char] * 200) for char in "xyz"}
    calls = []

    def tokenize(batch, *, add_special_tokens):
        calls.extend(document[0] for document in batch)
        return [SimpleNamespace(ids=[ord(document[0])]) for document in batch]

    def local_feed(name, selector, keys):
        path = tmp_path / name
        with path.open("w") as stream:
            for key in keys:
                stream.write(json.dumps({"text": texts[key], "url": "https://example.com"}) + "\n")
        return {"kind": "local", "path": str(path), "fmt": "json", "selector": selector}

    slot = "c4-100-domains"
    plan = {slot: ([], [local_feed("host.json", "host", "xz"), local_feed("generic.json", "", "xy")])}
    inventory = mix.Inventory(tmp_path, {"plan": plan})
    encoder = mix.Encoder(SimpleNamespace(encode_batch=tokenize), SimpleNamespace(is_contaminated=lambda text: False),
                          set(), {"host": {"example.com"}})
    with closing(inventory.db), ThreadPoolExecutor(max_workers=1) as executor:
        inventory.store(slot, "native", 0, 0, 0, encoder("", [{"text": texts["x"]}]))
        hashes.export_snapshot(tmp_path / "inventory.sqlite", tmp_path / hashes.ACTIVE)
        calls.clear()
        assert not mix.collect(inventory, plan, slot, "proxy", 6, executor, encoder, tmp_path)
        assert calls == ["z", "x", "y"]
        assert inventory.progress(slot, "proxy", 0, 0) == (2, "done")
        assert inventory.progress(slot, "proxy", 1, 0) == (2, "open")
        assert np.fromfile(tmp_path / f"{slot}.proxy.u32", dtype=mix.DTYPE).tolist() == [
            mix.BOS, ord("z"), mix.EOS, mix.BOS, ord("y"), mix.EOS,
        ]


def test_parallel_tar_reader_retries_from_last_prepared_row(tmp_path, monkeypatch):
    from queue import Queue
    import tarfile

    offsets = []
    def rows(unit, offset, scratch):
        offsets.append(offset)
        if offset == 0:
            yield {"text": "a"}
            raise tarfile.ReadError("unexpected end of data")
        yield {"text": "b"}

    monkeypatch.setattr(mix.sources, "rows", rows)
    monkeypatch.setattr(mix.time, "sleep", lambda _: None)
    queue = Queue()
    mix.prepare_shard({}, 0, _encode_parallel_fixture, tmp_path, queue, 1)
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    assert offsets == [0, 1]
    assert [kind for kind, _ in events] == ["batch", "retry", "batch", "done"]


def test_parallel_lance_reader_retries_http_failure_from_last_prepared_row(tmp_path, monkeypatch):
    from queue import Queue
    from types import SimpleNamespace

    import pyarrow as pa

    offsets = []

    class Fragment:
        def to_batches(self, *, offset, **kwargs):
            offsets.append(offset)
            if offset == 0:
                yield pa.record_batch({"text": ["a"]})
                raise pa.ArrowInvalid("External error: LanceError(IO): Generic S3 error: "
                                      "Error performing GET after 3 retries - HTTP error: error sending request")
            yield pa.record_batch({"text": ["b"]})

    table = SimpleNamespace(schema=SimpleNamespace(names=["text"]), get_fragment=lambda _: Fragment())
    monkeypatch.setattr(mix.sources, "dataset", lambda *_: table)
    monkeypatch.setattr(mix.time, "sleep", lambda _: None)
    queue = Queue()
    unit = {"uri": "fixture", "version": 1, "fragment": 0}
    mix.prepare_shard(unit, 0, _encode_parallel_fixture, tmp_path, queue, 1)
    events = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [kind for kind, _ in events] == ["batch", "retry", "batch", "done"]
    assert offsets == [0, 1]


def test_range_archive_resumes_partial_http_body_at_exact_byte(monkeypatch):
    import io
    from http.client import IncompleteRead

    from scripts import paloma_mix_sources as sources

    content = b"abcdefgh"
    calls = []

    class PartialResponse(io.BytesIO):
        def read(self, size=-1):
            raise IncompleteRead(super().read(2), size - 2)

    def fetch(url, byte_range):
        start, end = byte_range
        calls.append(byte_range)
        is_truncated = byte_range == (0, 7)
        response_type = PartialResponse if is_truncated else io.BytesIO
        response = response_type(content[start:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(content)}"}
        return response

    monkeypatch.setattr(sources, "request", fetch)
    monkeypatch.setattr(sources.RemoteArchive, "block_size", 8)
    with io.BufferedReader(sources.RemoteArchive("https://example.org/archive")) as reader:
        assert reader.read() == content
    assert calls == [(0, 0), (0, 7), (2, 7)]


def test_indexed_archive_reuses_rows_and_has_exact_restart_cursor(tmp_path, monkeypatch):
    import gzip
    import io
    import json
    import tarfile

    from scripts import paloma_mix_sources as sources

    records = "\n".join(json.dumps({"text": char}) for char in "abcddefghi").encode()
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        member = tarfile.TarInfo("sample.json")
        member.size = len(records)
        tar.addfile(member, io.BytesIO(records))
    payload = gzip.compress(raw.getvalue())
    requests = []

    def fetch(url, byte_range):
        requests.append(byte_range)
        start, end = byte_range
        response = io.BytesIO(payload[start:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}
        return response

    monkeypatch.setattr(sources, "request", fetch)
    monkeypatch.setattr(sources, "ARCHIVE_CACHE_RESERVE", 0)
    monkeypatch.setattr(sources, "ARCHIVE_CHUNK_ROWS", 4)
    monkeypatch.setattr(sources.RemoteArchive, "block_size", 16)
    monkeypatch.setattr(mix, "BATCH_ROWS", 1)
    unit = {"path": "https://zenodo.org/records/1/files/test.tar.gz", "fmt": "archive-json"}
    inventory = mix.Inventory(tmp_path, {"plan": "test"})
    assert mix.collect_indexed_archive(inventory, "slot", "native", 0, 0, unit, 0, 5,
                                       _encode_parallel_fixture, tmp_path, 2) == 5
    assert inventory.progress("slot", "native", 0, 0) == (6, "open")
    requests.clear()
    assert mix.collect_indexed_archive(inventory, "slot", "native", 0, 0, unit, 6, 9,
                                       _encode_parallel_fixture, tmp_path, 2) == 9
    assert requests == [(0, 0)]
    assert bytes(np.fromfile(tmp_path / "slot.native.u32", dtype=mix.DTYPE).tolist()) == b"abcdefghi"
    inventory.db.close()


def test_parallel_lance_fragments_preserve_cross_fragment_dedup(tmp_path, monkeypatch):
    import lance
    import pyarrow as pa
    from concurrent.futures import ThreadPoolExecutor

    uri = str(tmp_path / "data.lance")
    table = lance.write_dataset(pa.table({"text": list("abacd")}), uri, max_rows_per_file=2)
    items = [dict(uri=uri, version=1, fragment=frag.fragment_id) for frag in table.get_fragments()]
    monkeypatch.setattr(mix.sources, "units", lambda feed: items)
    monkeypatch.setattr(mix, "BATCH_ROWS", 1)
    inventory = mix.Inventory(tmp_path, {"plan": "test"})
    with ThreadPoolExecutor(1) as executor:
        assert not mix.collect(inventory, {"slot": ([], ["test"])}, "slot", "proxy", 4, executor,
                               _encode_parallel_fixture, tmp_path, source_workers=4)
    assert bytes(np.fromfile(tmp_path / "slot.proxy.u32", dtype=mix.DTYPE).tolist()) == b"adbc"
    inventory.db.close()

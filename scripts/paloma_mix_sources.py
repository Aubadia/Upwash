"""Source catalog and bounded readers for the two Paloma-shaped training mixes."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
import fcntl
from functools import lru_cache
import codecs
import gzip
import hashlib
from http.client import IncompleteRead
import html
import io
import os
import json
import lzma
from pathlib import Path
import random
import re
import shutil
import struct
import tarfile
from tempfile import NamedTemporaryFile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen
import zipfile

SEED = 42
C4_REV = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
DOLMA_REV = "7f48140530a023e9ea4c5cfb141160922727d4d3"
M2D2_REV = "6ae613ba744ee56f645aee9c577d04f7e3d48b30"
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
FALCON_REV = "c735840575b629292b41da8dde11dcd523d4f91c"
PTB_REV = "898f15861ffe1d10240370fb0ada4be0220d2ea6"
REDPAJAMA_REV = "8ab1ebd48f1819607dc09fb8fb4602c7c5dac28f"


class Unavailable(ValueError):
    """The published resource is inaccessible to this job."""


class UnsupportedSource(ValueError):
    """This archive did not expose a recognized document format."""


def request(url, byte_range=None):
    from huggingface_hub import get_token

    headers = {"User-Agent": "Upwash-Paloma-research/1"}
    if byte_range is not None:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    http_request = Request(url, headers=headers)
    if urlsplit(url).hostname == "huggingface.co" and (token := get_token()):
        http_request.add_unredirected_header("Authorization", f"Bearer {token}")
    for attempt in range(3):
        try:
            return urlopen(http_request, timeout=45)
        except HTTPError as error:
            if error.code in {401, 403, 404, 410}:
                raise Unavailable(f"HTTP {error.code} at {url}") from None
            if attempt == 2:
                raise
        except (OSError, URLError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)


@lru_cache(maxsize=None)
def hf_files(repo, rev, pattern):
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError, RepositoryNotFoundError

    api = HfApi()
    try:
        revision = rev or api.dataset_info(repo).sha
        paths = api.list_repo_files(repo, repo_type="dataset", revision=revision)
    except RepositoryNotFoundError:
        if repo != "togethercomputer/RedPajama-Data-1T-Sample":
            raise
        raise Unavailable(f"Author sample is unavailable: {repo}") from None
    except HfHubHTTPError as error:
        if error.response.status_code in {401, 403, 404, 410}:
            raise Unavailable(f"HTTP {error.response.status_code} at {repo}") from None
        raise
    matched = [f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{quote(path)}"
               for path in paths if re.fullmatch(pattern, path)]
    if not matched:
        raise UnsupportedSource(f"No files match {pattern} at {repo}@{revision}")
    return matched


def hf(repo, revision, pattern, fmt, selector=""):
    return dict(kind="hf", repo=repo, revision=revision, pattern=pattern, fmt=fmt, selector=selector)


def dolma_release(selector=""):
    return dict(kind="dolma-release", fmt="json", selector=selector)


def lance_source(name, selector=""):
    return dict(kind="lance", uri=f"s3://flock-datasets/{name}", version=1, selector=selector)


def dolma_mirror(name, selector=""):
    return lance_source(f"dolma-v1_7/{name}/train", selector)


def archive(url, fmt):
    return dict(kind="download", url=url, fmt=fmt)


def zenodo(record, filename, fmt):
    return archive(f"https://zenodo.org/records/{record}/files/{filename}?download=1", fmt)


def source_plan(ptb_train):
    c4 = hf("allenai/c4", C4_REV, r"en/c4-train.*\.json\.gz", "json")
    wiki = dolma_mirror("wiki")
    c4_proxy = dolma_mirror("c4-filtered")
    reddit = dolma_mirror("reddit")
    politics = dolma_mirror("reddit", "politics")
    ptb = (dict(kind="local", path=str(ptb_train), fmt="lines") if ptb_train else
           hf("FALcon6/ptb_text_only", PTB_REV, r"penn_treebank/train/.*\.parquet", "parquet"))
    return {
        "c4": ([c4], [c4_proxy]),
        "mc4-en": ([hf("allenai/c4", C4_REV, r"multilingual/c4-en\.tfrecord-.*\.json\.gz", "json")],
                   [dolma_mirror(f"cc_en_{name}") for name in ("head", "middle", "tail")]),
        "wikitext-103": ([hf("Salesforce/wikitext", WIKITEXT_REV,
                            r"wikitext-103-raw-v1/train-.*\.parquet", "parquet")], [wiki]),
        "ptb": ([ptb],
                [dolma_mirror(f"cc_news_{name}") for name in ("head", "middle", "tail")]),
        "redpajama": ([hf("togethercomputer/RedPajama-Data-1T-Sample", None,
                         r".*\.(?:parquet|jsonl(?:\.gz)?)", "auto"),
                       hf("ll922/RedPajama-Data-1T-Sample-Backup", REDPAJAMA_REV,
                          r"data/train-.*\.parquet", "parquet")],
                     [lance_source("slimpajama", "train")]),
        "falcon-refinedweb": ([hf("tiiuae/falcon-refinedweb", FALCON_REV,
                                r"data/train-.*\.parquet", "parquet")],
                             [dolma_mirror("falcon-refinedweb-filtered")]),
        "dolma": ([dolma_release()], [dict(kind="dolma-mirror", version=1, selector="")]),
        "m2d2-s2orc": ([hf("machelreid/m2d2", M2D2_REV,
                           r"data/(?:astro-ph|cond-mat|cs|econ|eess|math|nlin|physics|q-bio|q-fin|stat)_l1\.tar\.gz",
                           "m2d2")], [dolma_mirror("pes2o")]),
        "m2d2-wikipedia": ([hf("machelreid/m2d2", M2D2_REV, r"data/[A-Z][^/]*\.tar\.gz", "m2d2")],
                           [wiki, dolma_mirror("wikiref_megawika")]),
        "c4-100-domains": ([{**c4, "selector": "host"}], [dolma_mirror("c4-filtered", "host"), c4_proxy]),
        "dolma-100-subreddits": ([dolma_release("subreddit")], [dolma_mirror("reddit", "subreddit"), reddit]),
        "dolma-100-programming-languages": ([dolma_release("language")],
                                           [dolma_mirror("starcoder", "language"), dolma_mirror("starcoder")]),
        "twitteraae": ([archive("https://slanglab.cs.umass.edu/TwitterAAE/TwitterAAE-full-v1.zip", "tweets")],
                       [dolma_mirror("reddit", "short")]),
        "manosphere": ([zenodo(4007913, "ndjson.zip", "manosphere")], [reddit]),
        "gab": ([zenodo(3460400, "gab_posts_jan_2018.json.tar.gz", "archive-json")],
                [zenodo(2541324, "gab_ai_user_data.xz", "archive-json"), politics]),
        "4chan": ([zenodo(3606810, "pol_0616-1119_labeled.tar.zst", "archive-json")], [politics]),
    }


@lru_cache(maxsize=24)
def dataset(uri, version=1):
    import lance

    return lance.dataset(uri, version=version)


@lru_cache(maxsize=1)
def dolma_urls():
    url = f"https://huggingface.co/datasets/allenai/dolma/resolve/{DOLMA_REV}/urls/v1_5.txt"
    with request(url) as source:
        return tuple(source.read().decode().split())


def units(feed):
    kind = feed["kind"]
    sel = feed.get("selector", "")
    if kind == "hf":
        entries = [{"path": path, "fmt": feed["fmt"], "selector": sel}
                   for path in hf_files(feed["repo"], feed["revision"], feed["pattern"])]
    elif kind == "dolma-release":
        group = {"subreddit": "/reddit/", "language": "/stack/"}.get(sel, "/")
        entries = [{"path": path, "fmt": "json", "selector": sel}
                   for path in dolma_urls() if group in urlsplit(path).path]
    elif kind in {"lance", "dolma-mirror"}:
        if kind == "lance":
            uris = [feed["uri"]]
        else:
            pins = Path("/work/asciibase64/upwash/dclm-150m/dolma-v1_7/manifest-v1.json")
            uris = [uri for uri, _ in json.loads(pins.read_text())["dataset"]]
        entries = [{"uri": uri, "version": feed["version"], "fragment": fragment.fragment_id,
                    "selector": sel} for uri in uris
                   for fragment in dataset(uri, feed["version"]).get_fragments()]
    else:
        path = feed["path"] if kind == "local" else feed["url"]
        entries = [{"path": path, "fmt": feed["fmt"], "selector": sel}]
    entries.sort(key=lambda item: (item.get("path", item.get("uri", "")), item.get("fragment", 0)))
    random.Random(SEED).shuffle(entries)
    return entries


@contextmanager
def local_file(path, scratch):
    if not path.startswith(("https://", "http://")):
        yield Path(path)
        return
    cached = scratch / hashlib.sha256(path.encode()).hexdigest()
    partial = cached.with_suffix(".part")
    with cached.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if not cached.exists():
                with request(path) as source:
                    length = int(source.headers.get("Content-Length", 0))
                    # Keep the checked space for packed datasets and token spools.
                    if length and length + 85_000_000_000 > shutil.disk_usage(scratch).free:
                        raise OSError(f"Insufficient scratch space to stage {length} bytes from {path}")
                    with partial.open("wb") as destination:
                        shutil.copyfileobj(source, destination, length=2 ** 20)
                        destination.flush()
                        os.fsync(destination.fileno())
                    if length and partial.stat().st_size != length:
                        raise OSError(f"Incomplete download from {path}")
                partial.replace(cached)
            yield cached
        finally:
            partial.unlink(missing_ok=True)
            cached.unlink(missing_ok=True)


class RemoteArchive(io.RawIOBase):
    """Read published archives with bounded, verified HTTP byte ranges."""

    block_size = 4 * 1024 * 1024

    def __init__(self, url):
        self.url = url
        self.position = self.start = 0
        self.cache = b""
        with request(url, (0, 0)) as response:
            header = response.headers.get("Content-Range", "")
            match = re.fullmatch(r"bytes 0-0/(\d+)", header)
            if response.status != 206 or not match:
                raise UnsupportedSource(f"Range reads are unavailable for {url}")
            self.length = int(match[1])
            self.etag = response.headers.get("ETag")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=os.SEEK_SET):
        origin = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.length}[whence]
        new_position = origin + offset
        if new_position < 0:
            raise ValueError("Cannot seek before beginning of archive")
        self.position = new_position
        return new_position

    def read_range(self, start, end):
        data = bytearray()
        width = end - start + 1
        for attempt in range(8):
            offset = start + len(data)
            stop = min(end, offset + width - 1)
            with request(self.url, (offset, stop)) as response:
                etag = response.headers.get("ETag")
                if (response.status != 206
                        or response.headers.get("Content-Range") != f"bytes {offset}-{stop}/{self.length}"
                        or (self.etag and etag and self.etag != etag)):
                    raise UnsupportedSource(f"Remote archive changed range at {offset}: {self.url}")
                try:
                    chunk = response.read(stop - offset + 1)
                except IncompleteRead as error:
                    chunk = error.partial
                except (TimeoutError, ConnectionError):
                    chunk = b""
            if chunk:
                data.extend(chunk)
                if start + len(data) == end + 1:
                    return data
            else:
                # An empty response can also be cached upstream. Ask for
                # a smaller interval and leave the archive decoder in place.
                width = max(1, (stop - offset + 1) // 2)
                time.sleep(min(2 ** attempt, 4))
        raise EOFError(f"Remote archive returned a short range at {start + len(data)}: {self.url}")

    def load_block(self, start, end):
        return self.read_range(start, end)

    def readinto(self, buffer):
        if self.position >= self.length:
            return 0
        if not self.start <= self.position < self.start + len(self.cache):
            start = self.position // self.block_size * self.block_size
            end = min(start + self.block_size, self.length) - 1
            self.start, self.cache = start, self.load_block(start, end)
        offset = self.position - self.start
        size = min(len(buffer), len(self.cache) - offset)
        buffer[:size] = self.cache[offset:offset + size]
        self.position += size
        return size


# Cache only a bounded prefix of each large source. Work space stays available
# for the corpus spools and packed Lance outputs.
ARCHIVE_CACHE_LIMIT = 2 * 1024**3
ARCHIVE_CACHE_RESERVE = 85_000_000_000
ARCHIVE_CHUNK_ROWS = 16_384


def write_cache_file(path, write):
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            write(file)
            file.flush()
            os.fsync(file.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


class CachedArchive(RemoteArchive):
    """Fetch disjoint verified blocks ahead of a sequential decoder."""

    def __init__(self, url, scratch, *, workers=4):
        super().__init__(url)
        identity = hashlib.sha256(f"{url}\n{self.length}\n{self.etag}".encode()).hexdigest()
        self.directory = scratch / "archive-cache" / identity
        self.directory.mkdir(parents=True, exist_ok=True)
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.pending = {}

    def fetch_block(self, start):
        end = min(start + self.block_size, self.length) - 1
        path = self.directory / f"{start:012d}.block"
        if path.is_file() and path.stat().st_size == end - start + 1:
            return path.read_bytes()
        data = self.read_range(start, end)
        if (end < ARCHIVE_CACHE_LIMIT
                and shutil.disk_usage(self.directory).free >= ARCHIVE_CACHE_RESERVE + len(data)):
            write_cache_file(path, lambda destination: destination.write(data))
        return data

    def load_block(self, start, end):
        ahead = range(start, min(self.length, start + self.workers * self.block_size), self.block_size)
        for offset in tuple(self.pending):
            if offset not in ahead:
                self.pending.pop(offset).cancel()
        for offset in ahead:
            if offset not in self.pending:
                self.pending[offset] = self.executor.submit(self.fetch_block, offset)
        return self.pending.pop(start).result()

    def close(self):
        if executor := getattr(self, "executor", None):
            self.executor = None
            executor.shutdown(wait=True, cancel_futures=True)
        super().close()


def chunk_rows(path, skip=0):
    from itertools import islice

    with gzip.open(path, "rt", encoding="utf-8") as file:
        yield from (json.loads(line) for line in islice(file, skip, None))


def indexable_archive(unit):
    if unit.get("fmt") != "archive-json":
        return False
    url = urlsplit(unit["path"])
    return url.hostname == "zenodo.org" and url.path.endswith((".tar.gz", ".tar.zst"))


def indexed_archive_chunks(unit, offset, scratch):
    """Yield fixed raw-row ranges, starting at the committed row."""
    from itertools import islice

    url = unit["path"]
    with CachedArchive(url, scratch) as archive:
        directory = archive.directory / "rows"
        directory.mkdir(exist_ok=True)
        cached_size = sum(path.stat().st_size for path in directory.glob("*.jsonl.gz"))
        source = None
        decoded = 0
        start = offset // ARCHIVE_CHUNK_ROWS * ARCHIVE_CHUNK_ROWS
        while True:
            path = directory / f"{start:012d}.jsonl.gz"
            skip = max(0, offset - start)
            if path.is_file():
                yield start + skip, path, skip
            else:
                if source is None:
                    source = tar_rows(io.BufferedReader(archive), urlsplit(url).path, unit["fmt"])
                batch = list(islice(source, start - decoded, start - decoded + ARCHIVE_CHUNK_ROWS))
                decoded = start + len(batch)
                if not batch:
                    return
                if cached_size < ARCHIVE_CACHE_LIMIT and shutil.disk_usage(directory).free >= ARCHIVE_CACHE_RESERVE:
                    # Compress before publication so both cache bounds can be
                    # checked against the exact size.
                    payload = gzip.compress(b"".join(
                        (json.dumps(row, ensure_ascii=False) + "\n").encode() for row in batch
                    ), compresslevel=1)
                    free = shutil.disk_usage(directory).free
                    if (cached_size + len(payload) <= ARCHIVE_CACHE_LIMIT
                            and free >= ARCHIVE_CACHE_RESERVE + len(payload)):
                        write_cache_file(path, lambda destination: destination.write(payload))
                        cached_size += len(payload)
                        yield start + skip, path, skip
                    else:
                        yield start + skip, batch[skip:], 0
                else:
                    yield start + skip, batch[skip:], 0
                if len(batch) < ARCHIVE_CHUNK_ROWS:
                    return
            start += ARCHIVE_CHUNK_ROWS



def json_values(source):
    """Read JSON Lines or an array of JSON records from a text stream."""
    while first := source.read(1):
        if not first.isspace():
            break
    if first != "[":
        line = first + source.readline()
        if line.strip():
            yield json.loads(line)
        for line in source:
            if line.strip():
                yield json.loads(line)
        return
    decoder = json.JSONDecoder()
    data = ""
    while True:
        data = data.lstrip(" \n\r\t,")
        if not data or len(data) < 4096:
            data += source.read(2 ** 20)
        if data.startswith("]"):
            return
        try:
            item, end = decoder.raw_decode(data)
        except json.JSONDecodeError:
            more = source.read(2 ** 20)
            if not more:
                raise
            data += more
            continue
        yield item
        data = data[end:]


def posting_rows(item):
    if isinstance(item, dict):
        for key in ("text", "body", "content", "comment", "com", "post_text", "text_post", "message", "post"):
            text = item.get(key)
            if isinstance(text, str) and text.strip():
                if key == "com":
                    text = html.unescape(re.sub(r"<[^>]*>", "", text.replace("<br>", "\n")))
                yield {"text": text, "metadata": item.get("metadata", {})}
                return
        for key in ("post", "posts", "comments", "data", "messages"):
            if key in item:
                yield from posting_rows(item[key])
    elif isinstance(item, list):
        for row in item:
            yield from posting_rows(row)


def member_rows(stream, name, fmt):
    if name.endswith(".gz"):
        stream = gzip.GzipFile(fileobj=stream)
        name = name[:-3]
    if fmt == "m2d2":
        if Path(name).name != "train.txt":
            return
        for line in stream:
            if text := line.decode("utf-8").strip():
                yield {"text": text, "domain": Path(name).parent.name}
    elif fmt == "tweets":
        if Path(name).name not in {"twitteraae_all", "emnlp_release_all"}:
            return
        for line in stream:
            fields = line.decode("utf-8").rstrip("\r\n").split("\t")
            if len(fields) in {10, 11}:
                # Four demographic posteriors follow the JSON-encoded tweet.
                text = json.loads(fields[-5])
                if isinstance(text, str) and text.strip():
                    yield {"text": text}
    elif name.endswith((".json", ".jsonl", ".ndjson")):
        for item in json_values(codecs.getreader("utf-8")(stream)):
            yield from posting_rows(item)


def manosphere_member(archive, raw, member):
    # The released ZIP mixes ZIP64 offsets and 32-bit offsets. Python's
    # inferred prefix can add 4 GiB to offsets that precede that boundary.
    offsets = dict.fromkeys((member.header_offset, member.header_offset % (1 << 32)))
    for offset in offsets:
        raw.seek(offset)
        header = raw.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            continue
        name_len, extra_len = struct.unpack_from("<HH", header, 26)
        full_name = raw.read(name_len)
        if full_name != member.filename.encode("utf-8"):
            continue
        end = offset + len(header) + name_len + extra_len + member.compress_size
        if end <= archive.start_dir:
            located = copy(member)
            located.header_offset = offset
            located._end_offset = end
            return located
    raise zipfile.BadZipFile(f"No matching local header for {member.filename}")


def zip_rows(raw, fmt):
    with zipfile.ZipFile(raw) as archive:
        for member in sorted(archive.infolist(), key=lambda item: item.filename):
            path = Path(member.filename)
            if member.is_dir() or any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
                continue
            if fmt == "manosphere":
                if path.suffix != ".ndjson":
                    continue
                member = manosphere_member(archive, raw, member)
            with archive.open(member) as source:
                yield from member_rows(source, member.filename, fmt)


def archive_rows(path, url, fmt):
    name = Path(urlsplit(url).path).name
    if zipfile.is_zipfile(path):
        yield from zip_rows(path, fmt)
    elif name.endswith(".xz"):
        with lzma.open(path) as source:
            if source.peek(512)[257:262] == b"ustar":
                with tarfile.open(fileobj=source, mode="r|") as archive:
                    for member in archive:
                        if member.isfile():
                            yield from member_rows(archive.extractfile(member), member.name, fmt)
            else:
                yield from member_rows(source, name.removesuffix(".xz") + ".json", fmt)
    else:
        with path.open("rb") as raw:
            yield from tar_rows(raw, name, fmt)


def tar_rows(raw, name, fmt):
    with tarfile.open(fileobj=raw, mode="r|zst" if name.endswith(".zst") else "r|*") as archive:
        for member in archive:
            if member.isfile():
                yield from member_rows(archive.extractfile(member), member.name, fmt)


def file_rows(unit, scratch):
    fmt, url = unit["fmt"], unit["path"]
    if fmt == "auto":
        fmt = "parquet" if url.endswith(".parquet") else "json"
    name = urlsplit(url).path
    if url.startswith(("http://", "https://")):
        if fmt == "json" and name.endswith(".gz"):
            with request(url) as raw, gzip.GzipFile(fileobj=raw) as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
            return
        if fmt in {"archive-json", "m2d2", "tweets", "manosphere"} and name.endswith(
            (".tar.gz", ".tar.zst", ".zip")
        ):
            is_published_archive = urlsplit(url).hostname in {"zenodo.org", "slanglab.cs.umass.edu"}
            if is_published_archive or unit.get("range_archive"):
                raw = io.BufferedReader(RemoteArchive(url))
            else:
                raw = request(url)
            with raw:
                stream = zip_rows(raw, fmt) if name.endswith(".zip") else tar_rows(raw, name, fmt)
                first = next(stream, None)
                if first is None:
                    raise UnsupportedSource(f"No usable training records in {url}")
                yield first
                yield from stream
            return
    with local_file(url, scratch) as path:
        if fmt == "parquet":
            from pyarrow.parquet import ParquetFile

            file = ParquetFile(path)
            cols = [col for col in ("text", "content", "sentence", "meta", "metadata", "url") if col in file.schema.names]
            for batch in file.iter_batches(batch_size=1024, columns=cols):
                yield from batch.to_pylist()
        elif fmt in {"json", "lines"}:
            opener = gzip.open if url.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        yield {"text": line.strip()} if fmt == "lines" else json.loads(line)
        else:
            found = False
            for item in archive_rows(path, url, fmt):
                found = True
                yield item
            if not found:
                raise UnsupportedSource(f"No usable training records in {url}")


def rows(unit, offset, scratch):
    from itertools import islice

    if "uri" not in unit:
        yield from islice(file_rows(unit, scratch), offset, None)
        return
    from pyarrow import ArrowInvalid

    try:
        table = dataset(unit["uri"], unit["version"])
        cols = [key for key in ("text", "metadata", "_hf_split", "meta") if key in table.schema.names]
        fragment = table.get_fragment(unit["fragment"])
        for batch in fragment.to_batches(columns=cols, offset=offset, batch_size=1024, batch_readahead=2):
            yield from batch.to_pylist()
    except ArrowInvalid as error:
        message = str(error)
        if ("LanceError(IO)" in message and "Generic S3 error" in message
                and "error sending request" in message):
            raise ConnectionError(message) from error
        raise


def normalized(value):
    return re.sub(r"[^0-9a-z]", "", str(value).lower().replace("++", "plusplus").replace("#", "sharp"))


def candidate(row, selector, domain_sets):
    text = row.get("text") or row.get("content") or row.get("sentence")
    if not isinstance(text, str) or not text.strip():
        return None
    meta = row.get("metadata") or row.get("meta") or {}
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except ValueError:
            meta = {}
    if not isinstance(meta, dict):
        meta = {}
    if (row.get("_hf_split") or "train") != "train" or (meta.get("split") or "train") != "train":
        return None
    subreddit = str(meta.get("subreddit", row.get("subreddit", ""))).lower().removeprefix("r/")
    if selector == "host":
        try:
            domain = (urlsplit(str(row.get("url") or meta.get("url", ""))).hostname or "").lower()
        except ValueError:
            return None
        if domain not in domain_sets["host"] or len(text.split()) < 200:
            return None
    elif selector == "subreddit":
        domain = subreddit
        if domain not in domain_sets["subreddit"]:
            return None
    elif selector == "language":
        domain = normalized(meta.get("lang") or meta.get("language") or row.get("lang") or row.get("language", ""))
        if domain not in domain_sets["language"]:
            return None
    elif selector == "politics":
        domain = subreddit
        if domain not in {"politics", "worldnews", "news", "politicaldiscussion", "ukpolitics"}:
            return None
    elif selector == "short":
        domain = subreddit
        if len(text) > 280:
            return None
    else:
        domain = row.get("domain") or subreddit or meta.get("lang") or meta.get("redpajama_set_name") or ""
    return text, str(domain)

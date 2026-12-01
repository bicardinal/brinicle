# brinicle in Docker

The Docker image runs `brinicle-server`: a small C++ HTTP server over the same
engine as the Python library. There is no Python in the image. The in-process
library (`pip install brinicle`) is unchanged and remains the fastest way to use
brinicle; the server is for when your application is not in Python or not on the
same machine.

```bash
docker run -d -p 1984:1984 -v brinicle_data:/data --stop-timeout 600 ghcr.io/bicardinal/brinicle
```

Released images are published to `ghcr.io/bicardinal/brinicle` as `:<version>`
and `:latest`, from 0.1.4 on. To build from source
instead: `docker build -t brinicle .` (or `docker compose up -d`). (`--stop-timeout`: see [Shutdown](#shutdown-and-crashes).)

## Python client

```python
import numpy as np
from brinicle import Client

c = Client("http://localhost:1984")
c.create_index("docs", dim=384)

X = np.random.randn(1000, 384).astype(np.float32)
c.ingest("docs", [str(i) for i in range(1000)], X, mode="build")

print(c.search("docs", X[0], k=10))
print(c.search_with_distance("docs", X[0], k=3))
print(c.search_batch("docs", X[:5], k=10))

c.ingest("docs", ["1000"], np.random.randn(384), mode="upsert")
c.delete_items("docs", ["3", "4"])
```

For lower search latency, create the index with `quantization="sq8"` and
search with `compress_search=True` (l2 only; see
[Compressed Search](vector_engine.md#compressed-search)):

```python
c.create_index("fast", dim=384, quantization="sq8")
c.ingest("fast", [str(i) for i in range(1000)], X, mode="build")
print(c.search("fast", X[0], k=10, compress_search=True))
```

`Client` uses only the standard library and numpy. Use one `Client` per thread.

`ingest`, `rebuild_compact` and `optimize_graph` return when the build is done
(see [Builds are jobs](#builds-are-jobs)). Pass `wait=False` to get the running
job back immediately and call `c.wait_job(job)` later. A write sent while
another write on the same index is running waits for it and then runs.

## Same files, in-process or served

An index is the set of files `<data_dir>/<name>.*`. The server opens every
index it finds in its data directory on startup, and the library opens the
server's files directly:

```python
import brinicle
engine = brinicle.VectorEngine("/path/to/data/docs")   # dim, shards, configs come from the manifest
```

So you can build a large index in-process (fast, multi-threaded) and serve it
from the container by mounting the directory, or read the container's data in a
notebook. Writes from either side are seen by the other: searches reload
segments that changed on disk.

## Builds are jobs

An ingest uploads its rows in one request. As soon as the body is in, the
server answers `202` with a job and builds in the background; rebuild and
optimize work the same way. Poll `GET /jobs/{id}` (the Python client does this
for you) until `state` is `done` or `failed`:

```json
{"id": "3f2a9c1e-7", "index": "docs", "kind": "ingest", "state": "done", "error": null,
 "mode": "insert", "ingested": 5000, "rebuilt": false,
 "main_size": 105000, "delta_size": 5000, "started_ms": ..., "finished_ms": ...}
```

`rebuilt` says whether the main segment was rebuilt (a build, a merge of the
delta into it, or compaction), as opposed to only the small delta segment.

So a build that takes minutes does not depend on a client, proxy or load
balancer keeping one connection open. Searches keep running during a build,
at full speed, on the previous version of the index; the new data becomes
searchable when the build finishes.

One write runs at a time per index. Another write (ingest, delete, rebuild,
optimize, drop) sent meanwhile gets `423 Locked`; `GET /indexes/{name}` shows
`"busy": true` and the `running_job`. The Python client waits and retries on
`423` by itself.

Job records are kept in memory (the last 1000 finished ones). After a restart,
a job from before it returns `404`: if it had not finished, its changes were not
applied.

## Inserts, upserts and deletes

New vectors go to a small delta segment next to the main one. With
`optimize=true` (the default for ingest), the server keeps the delta at most
`delta_ratio` of the main segment (merging both into a new main segment when it
would grow past that), and once deleted vectors pass `delta_ratio` of the index
the next ingest compacts them away (or call `/optimize`). Each ingest rebuilds the delta segment, so send
inserts in batches (hundreds or thousands of rows per request) rather than one
row at a time.

With `optimize=false` the delta is never merged and grows with every insert,
making each insert slower than the last; call `/optimize` or `/rebuild`
yourself if you use it.

Deletes take effect immediately. An upsert deletes the old versions of its ids
first and then builds, so those ids are missing from search results until its
job finishes.

## HTTP API

Binary bodies are little-endian. Errors return `{"error": "..."}` with a 4xx/5xx status.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{"status":"ok","version","indexes"}` |
| GET | `/indexes` | | `{"indexes":[info, ...]}` |
| POST | `/indexes` | JSON, see below | info (201) |
| GET | `/indexes/{name}` | | info, incl. `busy`, `running_job` |
| DELETE | `/indexes/{name}` | | removes the index and its files |
| POST | `/indexes/{name}/ingest?mode=build\|insert\|upsert&optimize=true` | rows | job (202) |
| GET | `/jobs/{id}` | | job |
| POST | `/indexes/{name}/search?k=10&efs=&threshold=&distances=false&n_jobs=1&compress_search=false` | one float32 vector | `{"ids":[...]}` or `{"results":[{"id","distance"}]}` |
| POST | `/indexes/{name}/search/batch?k=10&efs=&threshold=&n_jobs=1&compress_search=false` | n float32 vectors | `{"ids":[[...], ...]}` |
| POST | `/indexes/{name}/delete` | `{"ids":[...]}` | `{"deleted","not_found"}` |
| POST | `/indexes/{name}/rebuild` | | job (202): rebuild from live vectors, drops deletes, merges the delta |
| POST | `/indexes/{name}/optimize` | | job (202): rebuilds only if needed; `rebuilt` says if it did |

Create body: `name` (1-64 of `A-Z a-z 0-9 _ -`), `dim`, and optionally
`dist_func` (`l2`, `cosine_distance`, `dot_product_distance`, `lexical`,
`autocomplete`), `n_shards`, `delta_ratio`, `M`, `ef_construction`, `ef_search`
(default `efs` for searches), `build_n_threads`, `seed`, `lexical_config`,
`autocomplete_config`, `quantization` (`"sq8"`, `l2` only: enables
`compress_search=true` on searches, see
[Compressed Search](vector_engine.md#compressed-search)). They are stored in
the index manifest.

**Ingest rows** are `[u16 id_len][id_len bytes of UTF-8 id][dim × float32]`,
repeated. The rows are streamed into the engine as they arrive, so an ingest
body has no size limit. A malformed or interrupted body is rejected with `400`
and leaves the index unchanged.

**Other bodies** (searches, deletes, create) are read into memory and limited
to `BRINICLE_MAX_BODY_MB` (`413` above it). They need a `Content-Length`;
chunked bodies are accepted only by `/ingest` (`411` elsewhere).

## Configuration

| Env | Flag | Default |
|---|---|---|
| `BRINICLE_DATA_DIR` | `--data-dir` | `/data` |
| `BRINICLE_PORT` | `--port` | `1984` |
| `BRINICLE_HOST` | `--host` | `0.0.0.0` |
| `BRINICLE_THREADS` | `--threads` | number of CPUs, at least 4 |
| `BRINICLE_MAX_BODY_MB` | `--max-body-mb` | `64` |

The server has no authentication. Publish its port only on a network you trust.

The image runs as uid 10001. A named volume (as above) just works; for a bind
mount, either `chown 10001` the directory or run with `--user "$(id -u):$(id -g)"`.

## Shutdown and crashes

On `SIGTERM` (`docker stop`) the server stops accepting requests and waits for
running build jobs to finish, then exits. Docker sends `SIGKILL` after
`--stop-timeout` seconds (10 by default), so give it as long as your largest
build takes; the compose file sets `stop_grace_period: 10m`.

Builds write to temporary files and replace the index files atomically, so a
crash or `SIGKILL` at any point leaves the previous version of the index
intact. The temporary files it leaves behind are removed when the server next
starts, and by any later build on that index (also in-process: the library
cleans them up on every `finalize`). Files that another process or container
is still writing are recognized and kept.

Back up an index by copying its files while no write is running on it (or with
the server stopped).

## Build options

```bash
docker build --build-arg BRINICLE_MARCH=x86-64-v4 -t brinicle:avx512 .
docker build --build-arg BRINICLE_MARCH=x86-64-v2 -t brinicle:compat .
docker build --build-arg BUILD_IMAGE=mirror.example/debian:trixie \
             --build-arg RUN_IMAGE=mirror.example/debian:trixie-slim \
             --build-arg APT_MIRROR=https://apt.example.org \
             --secret id=ca,src=/etc/ssl/certs/ca-certificates.crt -t brinicle .
```

The engine's SIMD code is selected at compile time. The default image needs an
x86-64 CPU with AVX2 and FMA (x86-64-v3, nearly every x86 server since about
2015). On a CPU without them the server exits at startup with a message naming
the missing instruction set, instead of crashing; build with
`BRINICLE_MARCH=x86-64-v2` for such CPUs, or `x86-64-v4` for AVX-512 hosts.
ARM is not supported yet.

The Debian base images ship without CA certificates, so an HTTPS apt mirror
needs the host's bundle via `--secret id=ca,...`. It is mounted only while apt
runs and is not part of the image.

Without Docker: `make server` builds `build-server/brinicle-server` for the local CPU.

## Limits of the server

- **Vector search only.** `ItemSearchEngine` and `AutocompleteEngine` encode text
  with a Python tokenizer. With the server, encode on the client with
  `brinicle.LexicalEncoder` and create the index with `dist_func="lexical"` (or
  `"autocomplete"`). Each index keeps its own `lexical_config` /
  `autocomplete_config`.
- **One machine.** No replication; an index is served by the server whose data
  directory holds it.

"""Thin client for brinicle-server (the Docker image).

Uses only the standard library and numpy. A Client keeps one keep-alive
connection and is not thread-safe: use one Client per thread.

Builds (ingest, rebuild, optimize) run on the server as background jobs. By
default the client waits for them by polling, so a long build never depends
on one HTTP request staying open. Pass wait=False to get the job and call
wait_job() later. A write sent while another write on the same index is
running is retried once that one finishes.

For in-process use, use brinicle.VectorEngine directly; the server and the
library read and write the same index files.
"""

from __future__ import annotations

import http.client
import json
import struct
import time
from typing import Any
from typing import Dict
from typing import Iterable
from typing import Iterator
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from urllib.parse import urlencode
from urllib.parse import urlsplit

import numpy as np

_LEXICAL_FIELDS = (
    "build_title_weight",
    "build_attr_weight",
    "build_category_weight",
    "build_subcategory_weight",
    "build_vector_weight",
    "build_category_penalty",
    "search_title_weight",
    "search_attr_weight",
    "search_category_weight",
    "search_subcategory_weight",
    "search_vector_weight",
    "search_category_penalty",
    "build_title_alpha",
    "build_title_beta",
    "search_title_alpha",
    "search_title_beta",
    "vector_normalized",
)
_AUTOCOMPLETE_FIELDS = (
    "search_length_penalty",
    "search_position_decay",
    "build_length_penalty",
    "build_position_decay",
)


class BrinicleError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


def _config_dict(cfg: Any, fields: Sequence[str]) -> Optional[Dict[str, Any]]:
    if cfg is None:
        return None
    if isinstance(cfg, dict):
        return dict(cfg)
    return {f: getattr(cfg, f) for f in fields if hasattr(cfg, f)}


def encode_rows(ids: Sequence[str], vectors: np.ndarray) -> Iterator[bytes]:
    """Yield the ingest body: [u16 id_len][utf-8 id][dim x f32 little-endian] per row."""
    vectors = np.ascontiguousarray(vectors, dtype="<f4")
    if vectors.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    if len(ids) != vectors.shape[0]:
        raise ValueError("ids and vectors have different lengths")
    chunk: List[bytes] = []
    for i, eid in enumerate(ids):
        b = str(eid).encode("utf-8")
        if not 0 < len(b) <= 0xFFFF:
            raise ValueError(f"id {eid!r} must be 1..65535 bytes of UTF-8")
        chunk.append(struct.pack("<H", len(b)))
        chunk.append(b)
        chunk.append(vectors[i].tobytes())
        if len(chunk) >= 3 * 4096:
            yield b"".join(chunk)
            chunk = []
    if chunk:
        yield b"".join(chunk)


class Client:
    def __init__(self, url: str = "http://localhost:1984", timeout: float = 600.0):
        parts = urlsplit(url)
        if parts.scheme not in ("http", ""):
            raise ValueError("only http:// URLs are supported")
        self._host = parts.hostname or "localhost"
        self._port = parts.port or 1984
        self._timeout = timeout
        self._conn: Optional[http.client.HTTPConnection] = None

    # ------------------------------------------------------------ transport

    def _connection(self) -> http.client.HTTPConnection:
        if self._conn is None:
            self._conn = http.client.HTTPConnection(
                self._host, self._port, timeout=self._timeout
            )
        return self._conn

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        body: Any = None,
        content_type: Optional[str] = None,
        streaming: bool = False,
    ) -> Any:
        if params:
            clean = {
                k: (str(v).lower() if isinstance(v, bool) else v)
                for k, v in params.items()
                if v is not None
            }
            if clean:
                path = f"{path}?{urlencode(clean)}"
        headers = {"Content-Type": content_type} if content_type else {}

        if streaming:
            # A streamed body cannot be replayed, so start on a fresh connection
            # instead of retrying on a keep-alive the server already closed.
            self.close()
            conn = self._connection()
            conn.request(method, path, body=body, headers=headers, encode_chunked=True)
            resp = conn.getresponse()
        else:
            for attempt in (0, 1):
                conn = self._connection()
                try:
                    conn.request(method, path, body=body, headers=headers)
                    resp = conn.getresponse()
                    break
                except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                    self.close()
                    if attempt:
                        raise

        data = resp.read()
        if resp.getheader("Connection", "").lower() == "close":
            self.close()
        payload = json.loads(data) if data else None
        if resp.status >= 400:
            msg = payload.get("error") if isinstance(payload, dict) else data.decode(errors="replace")
            raise BrinicleError(resp.status, msg)
        return payload

    def _json(self, method: str, path: str, obj: Any = None) -> Any:
        body = json.dumps(obj).encode() if obj is not None else None
        return self._request(method, path, body=body, content_type="application/json")

    # ------------------------------------------------------------ indexes

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/health")

    def list_indexes(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/indexes")["indexes"]

    def info(self, name: str) -> Dict[str, Any]:
        return self._request("GET", f"/indexes/{name}")

    def create_index(
        self,
        name: str,
        dim: int,
        dist_func: str = "l2",
        n_shards: int = 1,
        delta_ratio: float = 0.10,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 64,
        build_n_threads: int = 1,
        seed: int = 0,
        lexical_config: Any = None,
        autocomplete_config: Any = None,
        quantization: Optional[str] = None,
    ) -> Dict[str, Any]:
        """quantization="sq8" stores compressed vectors so searches can use
        compress_search=True (l2 only; fixed when the index is created)."""
        body: Dict[str, Any] = {
            "name": name,
            "dim": dim,
            "dist_func": dist_func,
            "n_shards": n_shards,
            "delta_ratio": delta_ratio,
            "M": M,
            "ef_construction": ef_construction,
            "ef_search": ef_search,
            "build_n_threads": build_n_threads,
            "seed": seed,
            "quantization": quantization,
        }
        lex = _config_dict(lexical_config, _LEXICAL_FIELDS)
        ac = _config_dict(autocomplete_config, _AUTOCOMPLETE_FIELDS)
        if lex is not None:
            body["lexical_config"] = lex
        if ac is not None:
            body["autocomplete_config"] = ac
        return self._json("POST", "/indexes", body)

    def drop_index(self, name: str) -> Dict[str, Any]:
        """Delete the index and all its files."""
        return self._when_idle(name, lambda: self._request("DELETE", f"/indexes/{name}"))

    # ------------------------------------------------------------ jobs

    def job(self, job_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/jobs/{job_id}")

    def wait_job(
        self, job: Any, timeout: Optional[float] = None, poll: float = 0.05
    ) -> Dict[str, Any]:
        """Wait until a job finishes and return it; raise if it failed or was lost."""
        job_id = job["id"] if isinstance(job, dict) else str(job)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                j = self.job(job_id)
            except BrinicleError as e:
                if e.status == 404:
                    raise BrinicleError(
                        404,
                        f"job {job_id} is gone: the server restarted before it finished",
                    ) from None
                raise
            if j["state"] == "done":
                return j
            if j["state"] == "failed":
                raise BrinicleError(500, f"{j['kind']} job {job_id} failed: {j['error']}")
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"job {job_id} still running after {timeout}s")
            time.sleep(poll)
            poll = min(poll * 1.5, 1.0)

    def _wait_idle(self, name: str, timeout: Optional[float]) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        poll = 0.05
        while self.info(name)["busy"]:
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(f"index {name!r} still busy after {timeout}s")
            time.sleep(poll)
            poll = min(poll * 1.5, 1.0)

    def _when_idle(self, name: str, call, timeout: Optional[float] = None):
        """Run a write, waiting and retrying while another write holds the index (423)."""
        while True:
            try:
                return call()
            except BrinicleError as e:
                if e.status != 423:
                    raise
            self._wait_idle(name, timeout)

    # ------------------------------------------------------------ writes

    def ingest(
        self,
        name: str,
        ids: Sequence[str],
        vectors: Any,
        mode: str = "upsert",
        optimize: bool = True,
        wait: bool = True,
        timeout: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build, insert or upsert. Returns the finished job (or the running one if wait=False).

        optimize=True (the default) keeps the delta segment at most
        delta_ratio of the main one and compacts deletes once they pass
        delta_ratio, so repeated inserts stay fast.
        """
        ids = list(ids)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        def submit():
            return self._request(
                "POST",
                f"/indexes/{name}/ingest",
                params={"mode": mode, "optimize": optimize},
                body=encode_rows(ids, vectors),
                content_type="application/octet-stream",
                streaming=True,
            )

        job = self._when_idle(name, submit, timeout)
        return self.wait_job(job, timeout) if wait else job

    def delete_items(self, name: str, ids: Iterable[str]) -> Tuple[int, List[str]]:
        ids = list(ids)
        r = self._when_idle(
            name, lambda: self._json("POST", f"/indexes/{name}/delete", {"ids": ids})
        )
        return r["deleted"], r["not_found"]

    def rebuild_compact(
        self, name: str, wait: bool = True, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """Rebuild from the live vectors only (drops deletes, merges the delta)."""
        job = self._when_idle(
            name, lambda: self._request("POST", f"/indexes/{name}/rebuild"), timeout
        )
        return self.wait_job(job, timeout) if wait else job

    def optimize_graph(
        self, name: str, wait: bool = True, timeout: Optional[float] = None
    ) -> Dict[str, Any]:
        """Rebuild only if deletes or the delta passed delta_ratio; job["rebuilt"] says if it did."""
        job = self._when_idle(
            name, lambda: self._request("POST", f"/indexes/{name}/optimize"), timeout
        )
        return self.wait_job(job, timeout) if wait else job

    # ------------------------------------------------------------ search

    def search(
        self,
        name: str,
        q: Any,
        k: int = 10,
        efs: Optional[int] = None,
        threshold: Optional[float] = None,
        n_jobs: int = 1,
        compress_search: bool = False,
    ) -> List[str]:
        q = np.ascontiguousarray(q, dtype="<f4").reshape(-1)
        r = self._request(
            "POST",
            f"/indexes/{name}/search",
            params={"k": k, "efs": efs, "threshold": threshold, "n_jobs": n_jobs,
                    "compress_search": compress_search},
            body=q.tobytes(),
            content_type="application/octet-stream",
        )
        return r["ids"]

    def search_with_distance(
        self,
        name: str,
        q: Any,
        k: int = 10,
        efs: Optional[int] = None,
        threshold: Optional[float] = None,
        n_jobs: int = 1,
        compress_search: bool = False,
    ) -> List[Tuple[str, float]]:
        q = np.ascontiguousarray(q, dtype="<f4").reshape(-1)
        r = self._request(
            "POST",
            f"/indexes/{name}/search",
            params={
                "k": k,
                "efs": efs,
                "threshold": threshold,
                "n_jobs": n_jobs,
                "distances": True,
                "compress_search": compress_search,
            },
            body=q.tobytes(),
            content_type="application/octet-stream",
        )
        return [(x["id"], x["distance"]) for x in r["results"]]

    def search_batch(
        self,
        name: str,
        Q: Any,
        k: int = 10,
        efs: Optional[int] = None,
        threshold: Optional[float] = None,
        n_jobs: int = 1,
        compress_search: bool = False,
    ) -> List[List[str]]:
        Q = np.ascontiguousarray(Q, dtype="<f4")
        if Q.ndim != 2:
            raise ValueError("Q must be a 2-D array")
        r = self._request(
            "POST",
            f"/indexes/{name}/search/batch",
            params={"k": k, "efs": efs, "threshold": threshold, "n_jobs": n_jobs,
                    "compress_search": compress_search},
            body=Q.tobytes(),
            content_type="application/octet-stream",
        )
        return r["ids"]

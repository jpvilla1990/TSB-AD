"""Chroma-backed vector database for raw time-series windows.

Provides index-based ID ingestion and batched kNN queries returning only
neighbour IDs and squared L2 distances.  Distances are squared L2 as
returned by Chroma's ``hnsw:space="l2"`` — convert at the call site:
``rms = sqrt(max(d2, 0) / W)``.

When an ``embedding_fn`` is configured, it is applied to every window
matrix at BOTH ingest and query time, so both sides live in the same
embedded vector space and all distances are measured there; otherwise
raw window vectors are stored and queried as-is.

RAM-capped sharding
-------------------
When ``max_ram_gb`` is set, ingestion probes the first sample to
determine the embedding dimension, estimates per-vector memory
(``dim * 4 bytes * hnsw_overhead_factor``), and computes how many
vectors fit per shard.  Each shard lives in its **own Chroma
PersistentClient** rooted at ``{path}/shard_{idx}/``.  After a shard is
ingested (or queried), its client is closed and ``malloc_trim(0)`` is
called to return freed pages to the OS, so only one shard's HNSW index
is resident in RAM at any time.

Queries fan out to ALL shards sequentially (open → query all batches →
close → trim) and merge results by ascending distance, taking the
global top-k.  This is exact for k-NN: the global top-k is always a
subset of the union of each shard's local top-k.

When ``max_ram_gb`` is None (or the data fits in one shard), a single
client is kept open for the lifetime of the VectorDB — same behaviour
as the original unsharded implementation, no per-operation I/O overhead.
"""

from __future__ import annotations

import ctypes
import os
import time

import numpy as np
import chromadb
from chromadb.config import Settings

# glibc malloc_trim: returns free pages to the OS.  Without this, Python's
# allocator retains freed memory and RSS never drops after client.close().
try:
    _libc = ctypes.CDLL("libc.so.6")
    _libc.malloc_trim.argtypes = [ctypes.c_size_t]
    _libc.malloc_trim.restype = ctypes.c_int
except (OSError, AttributeError):
    _libc = None


def _malloc_trim():
    """Return free heap pages to the OS (no-op on non-glibc platforms)."""
    if _libc is not None:
        try:
            _libc.malloc_trim(0)
        except Exception:
            pass


class VectorDB:
    """Chroma-based vector store with optional RAM-capped sharding.

    Parameters
    ----------
    path : str, optional
        Base persistence directory.  Shards live in ``{path}/shard_{idx}/``.
    embedding_fn : callable, optional
        Applied to every window matrix (ingest AND query) before storage
        / retrieval, mapping (M, dim) raw windows -> (M, E) embeddings.
    max_ram_gb : float, optional
        Approximate RAM budget per shard (GB).  When set and the input
        exceeds the per-shard vector budget, ingestion spills into
        additional shards, each in its own Chroma client + subdirectory.
        None disables sharding (single client kept open).
    hnsw_overhead_factor : float
        Multiplier over raw vector bytes (dim * 4) to account for HNSW
        graph overhead.  Default 2.0 (conservative; measured ~1.7-1.8x
        empirically for 51200-dim vectors).
    """

    def __init__(self, path: str | None = None,
                 embedding_fn: "callable | None" = None,
                 max_ram_gb: float | None = None,
                 hnsw_overhead_factor: float = 2.0):
        self._base_path = path or "./vectorDatabase"
        self._embedding_fn = embedding_fn
        self.max_ram_gb = max_ram_gb
        self.hnsw_overhead_factor = float(hnsw_overhead_factor)

        # Shard metadata.  Clients are opened on demand and closed after
        # each operation when sharding; kept open when not sharding.
        self._shard_dirs: list[str] = []
        self._shard_counts: list[int] = []
        self._shard_name: str | None = None
        self._search_ef: int = 4096
        self._dim: int | None = None

        # Single-client mode state (used when not sharding).
        self._client = None
        self._collection = None
        self._single_mode = True   # True until a 2nd shard is needed

    # ------------------------------------------------------------------ #
    def _embed(self, Z: np.ndarray) -> np.ndarray:
        """Apply the configured embedding function (or identity)."""
        if self._embedding_fn is None:
            return Z
        out = self._embedding_fn(Z)
        return np.ascontiguousarray(np.asarray(out, dtype=np.float32))

    # ------------------------------------------------------------------ #
    def close(self):
        """Release any open client and stop its system."""
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
            self._collection = None
            _malloc_trim()

    # ------------------------------------------------------------------ #
    def set_collection(self, name: str = "rafa", search_ef: int = 4096):
        """Set the base collection name.  Shards are created lazily."""
        self.close()
        self._shard_name = name
        self._search_ef = search_ef
        self._shard_dirs = []
        self._shard_counts = []
        self._dim = None
        self._single_mode = True

    # ------------------------------------------------------------------ #
    def _shard_dir(self, idx: int) -> str:
        return os.path.join(self._base_path, f"shard_{idx}")

    def _open_shard_client(self, idx: int):
        """Open a Chroma client + collection for shard ``idx``."""
        dir_path = self._shard_dir(idx)
        os.makedirs(dir_path, exist_ok=True)
        client = chromadb.PersistentClient(
            path=dir_path,
            settings=Settings(anonymized_telemetry=False),
        )
        coll = client.get_or_create_collection(
            name=self._shard_name,
            metadata={
                "hnsw:space": "l2",
                "hnsw:construction_ef": 200,
                "hnsw:M": 64,
                "hnsw:search_ef": self._search_ef,
            },
        )
        return client, coll

    def _ensure_shard_registered(self, idx: int):
        """Register shard ``idx`` metadata if not already present."""
        while len(self._shard_dirs) <= idx:
            self._shard_dirs.append(self._shard_dir(len(self._shard_dirs)))
            self._shard_counts.append(0)

    # ------------------------------------------------------------------ #
    def _probe_dim(self, Z: np.ndarray) -> int | None:
        """Probe embedding dimension from the first row (cached)."""
        if self._dim is None and Z.shape[0] > 0:
            sample = np.ascontiguousarray(Z[:1], dtype=np.float32)
            self._dim = int(self._embed(sample).shape[1])
        return self._dim

    def _max_per_shard(self) -> int | None:
        """Max vectors per shard from the RAM cap and probed dim."""
        if self.max_ram_gb is None or self._dim is None:
            return None
        bytes_per_vec = self._dim * 4 * self.hnsw_overhead_factor
        return max(1, int(self.max_ram_gb * 1024**3 / max(1, bytes_per_vec)))

    # ------------------------------------------------------------------ #
    def count(self) -> int:
        """Total documents across all shards (cached from ingest)."""
        if self._single_mode and self._collection is not None:
            return int(self._collection.count())
        return sum(self._shard_counts)

    # ------------------------------------------------------------------ #
    def ingest(self, Z: np.ndarray, ids: list[str] | None = None,
               batch_size: int | None = None):
        """Add raw windows, spilling into additional shards when the
        RAM cap is set and the input exceeds the per-shard budget.

        Each shard is ingested through its own Chroma client, which is
        closed + malloc_trim'd afterwards so only one shard's index is
        resident at a time.
        """
        Z = np.atleast_2d(np.asarray(Z))
        M = Z.shape[0]
        if ids is None:
            ids = [str(i) for i in range(M)]
        elif len(ids) != M:
            raise ValueError(f"ids length {len(ids)} != number of rows {M}")

        dim = self._probe_dim(Z)
        if dim is None:
            dim = Z.shape[1]
            self._dim = dim

        if batch_size is None:
            batch_size = max(1, min(2000, 2_000_000 // max(1, dim)))

        max_per = self._max_per_shard()
        if max_per is None or M <= max_per:
            self._ingest_single(Z, ids, batch_size)
            return

        # Multi-shard path.
        n_shards = (M + max_per - 1) // max_per
        print(f"VectorDB: RAM cap {self.max_ram_gb}GB, dim={dim}, "
              f"~{max_per} vec/shard -> {M} vectors in {n_shards} shards",
              flush=True)
        self._single_mode = False
        # Close any single-mode client; shards manage their own clients.
        self.close()
        rng = np.random.default_rng(0)
        for shard_idx in range(n_shards):
            self._ensure_shard_registered(shard_idx)
            s = shard_idx * max_per
            e = min(s + max_per, M)
            client, coll = self._open_shard_client(shard_idx)
            try:
                self._ingest_into_coll(coll, Z[s:e], ids[s:e], batch_size, rng)
                self._shard_counts[shard_idx] = int(coll.count())
            finally:
                try:
                    client.close()
                except Exception:
                    pass
                _malloc_trim()
            print(f"  shard {shard_idx}: {e - s} vectors ingested "
                  f"(total {sum(self._shard_counts)})", flush=True)

    def _ingest_single(self, Z, ids, batch_size):
        """Single-shard ingest: one client kept open (original behaviour)."""
        if self._client is None:
            os.makedirs(self._base_path, exist_ok=True)
            self._client = chromadb.PersistentClient(
                path=self._base_path,
                settings=Settings(anonymized_telemetry=False),
            )
            self._collection = self._client.get_or_create_collection(
                name=self._shard_name,
                metadata={
                    "hnsw:space": "l2",
                    "hnsw:construction_ef": 200,
                    "hnsw:M": 64,
                    "hnsw:search_ef": self._search_ef,
                },
            )
            self._ensure_shard_registered(0)
            self._shard_dirs[0] = self._base_path
        rng = np.random.default_rng(0)
        self._ingest_into_coll(self._collection, Z, ids, batch_size, rng)
        self._shard_counts[0] = int(self._collection.count())

    def _ingest_into_coll(self, coll, Z, ids, batch_size, rng):
        """Batched adds into one collection with jitter."""
        M = Z.shape[0]
        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            batch = np.ascontiguousarray(Z[s:e], dtype=np.float32)
            batch = self._embed(batch)
            batch = batch + rng.normal(
                0.0, 1e-5, size=batch.shape).astype(np.float32)
            coll.add(ids=ids[s:e], embeddings=batch)

    # ------------------------------------------------------------------ #
    def query_batch(self, Z: np.ndarray, k_fetch: int,
                    batch_size: int | None = None,
                    max_retries: int = 5,
                    retry_sleep: float = 0.05):
        """Return neighbour int64 IDs and squared-L2 distances.

        When sharding, each shard is opened, queried across all batches,
        closed + malloc_trim'd, then results are merged by ascending
        distance (global top-k).  Exact for k-NN: the global top-k is a
        subset of the union of each shard's local top-k.

        Returns
        -------
        ids   : (M, k_fetch) int64 array  (−1 = missing)
        dists : (M, k_fetch) float array  (squared L2; NaN = missing)
        """
        Z = np.atleast_2d(np.asarray(Z))
        M = Z.shape[0]

        dim = self._probe_dim(Z)
        if dim is None:
            dim = Z.shape[1]

        if batch_size is None:
            batch_size = max(1, min(512, 2_000_000 // max(1, dim)))

        total_count = self.count()
        if total_count == 0:
            return (np.full((M, 1), -1, dtype=np.int64),
                    np.full((M, 1), np.nan, dtype=np.float64))
        k_fetch = max(1, min(k_fetch, total_count))

        if self._single_mode:
            return self._query_single_coll(
                self._collection, Z, k_fetch, batch_size,
                max_retries, retry_sleep)

        # Multi-shard: query each shard sequentially, merging by distance.
        n_shards = len(self._shard_dirs)
        shard_ids = []
        shard_dists = []
        for shard_idx in range(n_shards):
            if self._shard_counts[shard_idx] == 0:
                shard_ids.append(np.full((M, k_fetch), -1, dtype=np.int64))
                shard_dists.append(np.full((M, k_fetch), np.nan))
                continue
            client, coll = self._open_shard_client(shard_idx)
            try:
                ids, dists = self._query_single_coll(
                    coll, Z, k_fetch, batch_size, max_retries, retry_sleep)
            finally:
                try:
                    client.close()
                except Exception:
                    pass
                _malloc_trim()
            shard_ids.append(ids)
            shard_dists.append(dists)

        S = len(shard_ids)
        all_ids = np.stack(shard_ids, axis=1).reshape(M, S * k_fetch)
        all_dists = np.stack(shard_dists, axis=1).reshape(M, S * k_fetch)

        # NaN -> +inf so invalid slots sort to the end.
        dists_sort = np.where(np.isfinite(all_dists), all_dists, np.inf)
        sort_idx = np.argsort(dists_sort, axis=1, kind="stable")
        sorted_ids = np.take_along_axis(all_ids, sort_idx, axis=1)
        sorted_dists = np.take_along_axis(all_dists, sort_idx, axis=1)

        merged_ids = sorted_ids[:, :k_fetch].copy()
        merged_dists = sorted_dists[:, :k_fetch].copy()
        invalid = ~np.isfinite(merged_dists)
        merged_ids[invalid] = -1
        merged_dists[invalid] = np.nan
        return merged_ids, merged_dists

    def _query_single_coll(self, coll, Z, k_fetch, batch_size,
                            max_retries, retry_sleep):
        """Query one collection.  Returns (M, k_fetch) shaped arrays,
        padding with -1/NaN when the collection has fewer than k_fetch
        rows."""
        M = Z.shape[0]
        ids_arr = np.full((M, k_fetch), -1, dtype=np.int64)
        dists_arr = np.full((M, k_fetch), np.nan, dtype=np.float64)

        count = int(coll.count())
        if count == 0:
            return ids_arr, dists_arr
        k_actual = max(1, min(k_fetch, count))

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            batch = np.ascontiguousarray(Z[s:e], dtype=np.float64)
            batch = self._embed(batch)
            result = None
            last_exc = None
            for attempt in range(max_retries):
                try:
                    result = coll.query(
                        n_results=k_actual,
                        query_embeddings=np.ascontiguousarray(
                            batch, dtype=np.float32),
                        include=["distances"],
                    )
                    break
                except RuntimeError as exc:
                    last_exc = exc
                    if attempt < max_retries - 1:
                        time.sleep(retry_sleep * (attempt + 1))
            if result is None:
                raise RuntimeError(
                    f"Chroma HNSW query failed after {max_retries} attempts "
                    f"(batch rows {s}:{e} of {M}, coll size {count}, "
                    f"k={k_actual}): {last_exc!r}. "
                    "This usually means the HNSW index is still being built "
                    "or was left fragmented in the persistence directory; "
                    "re-run the series or wipe the temp DB dir."
                ) from last_exc
            for r in range(e - s):
                row = s + r
                n_ids = result["ids"][r]
                n_dists = result["distances"][r]
                n = len(n_ids) if n_ids is not None else 0
                if n > 0:
                    ids_arr[row, :n] = np.asarray(n_ids).astype(np.int64)
                    dists_arr[row, :n] = np.asarray(
                        n_dists, dtype=np.float64)
        return ids_arr, dists_arr

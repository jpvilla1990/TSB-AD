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
vectors fit per shard.  The configured cap is additionally clamped by
the live ``MemAvailable`` (minus a margin), because the cap budgets
only the shard's HNSW index while the process baseline (torch +
foundation model + Chroma) is already resident — a fixed cap alone gets
the worker OOM-killed on memory-constrained hosts.  Each shard lives in
its **own Chroma PersistentClient** rooted at ``{path}/shard_{idx}/``.
After a shard is ingested (or queried), its client is closed and
``malloc_trim(0)`` is called to return freed pages to the OS, so only
one shard's HNSW index is resident in RAM at any time.

Queries fan out to ALL shards in row blocks (open → query block →
close → trim) and fold each shard's local top-k into a running global
top-k.  This is exact for k-NN: the global top-k is always a subset of
the union of each shard's local top-k, and folding one shard at a time
keeps merge memory independent of the shard count.  Each block is
embedded once and replayed to every shard, so model inference costs M
embeddings in total rather than M per shard.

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


def _mem_available_gb() -> float | None:
    """MemAvailable from /proc/meminfo in GB (None when unreadable)."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024 / 1024  # kB -> GB
    except (OSError, IndexError, ValueError):
        pass
    return None


# Live-RAM clamping for the shard budget: the configured cap budgets only
# a shard's HNSW index, while the process baseline (torch + foundation
# model + Chroma) is already resident — so the index must fit in what the
# OS can still spare, not in the configured number alone.  Without this
# clamp a fixed cap gets the worker SIGKILLed by the OOM killer on
# memory-constrained hosts (observed mid-ingest on 51200-dim embeddings).
_LIVE_RAM_MARGIN_GB = 0.5   # embed batches, Chroma tolist(), merge temps
_LIVE_RAM_FLOOR_GB = 0.25   # always make progress; swap absorbs the rest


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
    query_block_budget_bytes : int, optional
        Transient byte budget for one sharded-query block's merge
        arrays.  None (default) adapts to live MemAvailable, clamped to
        [64 MiB, 512 MiB].
    """

    def __init__(self, path: str | None = None,
                 embedding_fn: "callable | None" = None,
                 max_ram_gb: float | None = None,
                 hnsw_overhead_factor: float = 2.0,
                 query_block_budget_bytes: int | None = None):
        self._base_path = path or "./vectorDatabase"
        self._embedding_fn = embedding_fn
        self.max_ram_gb = max_ram_gb
        self.hnsw_overhead_factor = float(hnsw_overhead_factor)
        self.query_block_budget_bytes = query_block_budget_bytes

        # Shard metadata.  Clients are opened on demand and closed after
        # each operation when sharding; kept open when not sharding.
        self._shard_dirs: list[str] = []
        self._shard_counts: list[int] = []
        self._shard_name: str | None = None
        self._search_ef: int = 4096
        self._dim: int | None = None
        self._effective_budget_gb: float | None = None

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
        budget_gb = self._live_shard_budget_gb()
        self._effective_budget_gb = budget_gb
        bytes_per_vec = self._dim * 4 * self.hnsw_overhead_factor
        return max(1, int(budget_gb * 1024**3 / max(1, bytes_per_vec)))

    def _live_shard_budget_gb(self) -> float:
        """Configured cap clamped by the RAM the OS can actually spare.

        See the module-level note on live-RAM clamping.  Returns the
        configured cap unchanged when /proc/meminfo is unavailable; a
        configured cap below the floor is always honoured.
        """
        cap = float(self.max_ram_gb)
        avail = _mem_available_gb()
        if avail is None:
            return cap
        clamped = min(cap, max(_LIVE_RAM_FLOOR_GB,
                               avail - _LIVE_RAM_MARGIN_GB))
        if clamped < cap - 1e-9:
            print(f"VectorDB: live-RAM clamp: shard budget {cap:.4g}GB -> "
                  f"{clamped:.4g}GB (MemAvailable {avail:.2f}GB)", flush=True)
        return clamped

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
            print(f"VectorDB: ingestion complete: 1 database created "
                  f"(single collection at {self._base_path}, no sharding)",
                  flush=True)
            return

        # Multi-shard path.
        n_shards = (M + max_per - 1) // max_per
        print(f"VectorDB: RAM cap {self.max_ram_gb:.4g}GB (effective "
              f"{self._effective_budget_gb:.4g}GB), dim={dim}, "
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
        print(f"VectorDB: ingestion complete: {n_shards} databases created "
              f"(shard_0 .. shard_{n_shards - 1} under {self._base_path})",
              flush=True)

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

        When sharding, rows are processed in blocks: each block is
        embedded once, fanned out to every shard sequentially (open ->
        query block -> close -> trim), and each shard's local top-k is
        folded into a running global top-k.  Exact for k-NN: the global
        top-k is a subset of the union of each shard's local top-k, and
        folding one shard at a time bounds merge memory independently of
        the shard count.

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
            self._dim = dim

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

        return self._query_sharded(Z, k_fetch, batch_size,
                                   max_retries, retry_sleep)

    # ------------------------------------------------------------------ #
    def _query_block_budget_bytes(self) -> int:
        """Transient byte budget for one sharded-query block's arrays.

        Adaptive: what the OS can spare right now, minus the resident
        shard index (estimated with the same per-vector factor ingest
        uses) and a safety margin, clamped to [64 MiB, 512 MiB].  A fixed
        constructor override wins when set.
        """
        if self.query_block_budget_bytes is not None:
            return int(self.query_block_budget_bytes)
        avail = _mem_available_gb()
        if avail is None:
            return 256 * 1024**2
        idx_gb = 0.0
        if self._dim is not None and self._shard_counts:
            idx_gb = (max(self._shard_counts) * self._dim * 4
                      * self.hnsw_overhead_factor) / 1024**3
        live = avail - idx_gb - 0.25   # safety margin for embed/merge temps
        return int(min(max(live, 0.0625), 0.5) * 1024**3)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _merge_topk(run_ids, run_dists, sids, sdists, k):
        """Exact top-k merge of a running best with one shard's local top-k.

        The global top-k over all shards folded in so far is always
        contained in (running top-k ∪ new shard's top-k), so folding
        shards in one at a time is exact.  Invalid slots (padded
        -1/NaN) sort last via +inf.

        Memory bound: the inputs are at most (B, 2k) columns combined,
        and the output is ALWAYS exactly (B, k) — everything beyond the
        top-k is discarded here — so the running arrays never grow with
        the shard count, no matter how many shards are folded in.
        """
        ids = np.concatenate([run_ids, sids], axis=1)
        dists = np.concatenate([run_dists, sdists], axis=1)
        dists = np.where(np.isfinite(dists), dists, np.inf)
        n = dists.shape[1]
        if n > k:
            idx = np.argpartition(dists, k - 1, axis=1)[:, :k]
            order = np.argsort(np.take_along_axis(dists, idx, axis=1),
                               axis=1, kind="stable")
            idx = np.take_along_axis(idx, order, axis=1)
        else:
            idx = np.argsort(dists, axis=1, kind="stable")
        out_ids = np.take_along_axis(ids, idx, axis=1)
        out_dists = np.take_along_axis(dists, idx, axis=1)
        if idx.shape[1] < k:
            # fewer candidates than k: pad invalid slots at the tail
            pad = k - idx.shape[1]
            out_ids = np.concatenate(
                [out_ids, np.full((ids.shape[0], pad), -1, dtype=np.int64)],
                axis=1)
            out_dists = np.concatenate(
                [out_dists, np.full((ids.shape[0], pad), np.inf)], axis=1)
        # Hard guarantee: never return more than k neighbours — the rest
        # is discarded above, so folding N shards costs O(k) memory, not
        # O(N*k).  Fails loudly if this ever regresses.
        assert out_ids.shape[1] == k and out_dists.shape[1] == k, (
            f"_merge_topk returned width {out_ids.shape[1]}, expected {k}")
        return out_ids, out_dists

    # ------------------------------------------------------------------ #
    def _query_sharded(self, Z, k_fetch, batch_size, max_retries,
                       retry_sleep):
        """Query all shards in row blocks with a bounded-memory merge.

        One shard index is resident at a time (open -> query block ->
        close -> trim).  Each block is embedded ONCE, in the same
        ``batch_size`` chunks the single-collection path uses, and the
        pre-embedded rows are replayed to every shard — model inference
        costs M embeddings in total, not M per shard.  Block boundaries
        stay aligned to the embed-chunk grid so pre-embedded rows match
        the single-collection path exactly.
        """
        M = Z.shape[0]
        n_shards = len(self._shard_dirs)
        edim = self._dim if self._dim is not None else Z.shape[1]
        ids_arr = np.full((M, k_fetch), -1, dtype=np.int64)
        dists_arr = np.full((M, k_fetch), np.nan, dtype=np.float64)

        # Resident bytes per query row while merging one block:
        # pre-embedded block (edim*4) + running top-k and one shard's
        # local top-k with concat/partition temporaries (~10*k*16).
        per_row = max(1, edim * 4 + 10 * k_fetch * 16)
        budget = self._query_block_budget_bytes()
        block = max(batch_size, int(budget // per_row))
        block = max(batch_size, (block // batch_size) * batch_size)
        block = min(block, M)
        print(f"VectorDB: sharded query: {n_shards} shards, {M} rows in "
              f"blocks of {block} (merge budget {budget / 1024**2:.0f}MiB)",
              flush=True)

        for s in range(0, M, block):
            e = min(s + block, M)
            B = e - s
            blk = np.ascontiguousarray(Z[s:e], dtype=np.float64)
            emb = np.empty((B, edim), dtype=np.float32)
            for c in range(0, B, batch_size):
                emb[c:c + batch_size] = self._embed(blk[c:c + batch_size])
            run_ids = np.full((B, k_fetch), -1, dtype=np.int64)
            run_dists = np.full((B, k_fetch), np.inf)
            for shard_idx in range(n_shards):
                if self._shard_counts[shard_idx] == 0:
                    continue
                client, coll = self._open_shard_client(shard_idx)
                try:
                    sids, sdists = self._query_single_coll(
                        coll, blk, k_fetch, batch_size, max_retries,
                        retry_sleep, preembedded=emb)
                finally:
                    try:
                        client.close()
                    except Exception:
                        pass
                    _malloc_trim()
                run_ids, run_dists = self._merge_topk(
                    run_ids, run_dists, sids, sdists, k_fetch)
            ids_arr[s:e] = run_ids
            dists_arr[s:e] = run_dists

        invalid = ~np.isfinite(dists_arr)
        ids_arr[invalid] = -1
        dists_arr[invalid] = np.nan
        return ids_arr, dists_arr

    def _query_single_coll(self, coll, Z, k_fetch, batch_size,
                            max_retries, retry_sleep, preembedded=None):
        """Query one collection.  Returns (M, k_fetch) shaped arrays,
        padding with -1/NaN when the collection has fewer than k_fetch
        rows.  When ``preembedded`` is given (rows already embedded by
        the caller, e.g. a sharded-query block), it is used instead of
        embedding ``Z`` here."""
        M = Z.shape[0]
        ids_arr = np.full((M, k_fetch), -1, dtype=np.int64)
        dists_arr = np.full((M, k_fetch), np.nan, dtype=np.float64)

        count = int(coll.count())
        if count == 0:
            return ids_arr, dists_arr
        k_actual = max(1, min(k_fetch, count))

        for s in range(0, M, batch_size):
            e = min(s + batch_size, M)
            if preembedded is not None:
                batch = np.ascontiguousarray(preembedded[s:e],
                                             dtype=np.float32)
            else:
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

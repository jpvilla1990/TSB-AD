"""Tests for the RAFA v3 self-reference sparsity detector.

Covers:
  1. Score shape/finiteness and bounds: default (density-only) score =
     max(0, 1 - count/median_s_in_r), so 0 <= score <= 1.
  2. Calibration: radius = P50 of the kNN squared-L2 distance sample
     (checked against a brute-force recompute).
  3. Spike detection: a level spike must score above quiet segments.
  4. Edge cases: series shorter than 2W must raise an actionable error
     (too short for RAFA calibration with that window).
  5. Scoring path: per-window count vs. brute force (Chroma/HNSW
     path), on a small series.

Run with pytest, or standalone:
    ./.venv/bin/python tests/test_rafa.py
"""

from __future__ import annotations

import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from TSB_AD.models.RAFA import RAFA  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Range + quantization
# --------------------------------------------------------------------------- #
def test_scores_shape_and_bounds():
    W = 32
    k = 5
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(0, 1, 2000))
    d = RAFA(slidingWindow=W, n_neighbors=k).fit(x)
    s = d.decision_scores_
    assert s.shape == (len(x),)
    assert np.isfinite(s).all()
    # Default = density only: score = max(0, 1 - count/median_s_in_r) in [0, 1]
    # (median_s_in_r = median in-radius count over the calibration rows).
    assert s.max() <= 1.0 + 1e-9
    assert s.min() >= 0.0  # ReLU clamped
    d.close()


# --------------------------------------------------------------------------- #
# 2. Calibration values vs. brute force
# --------------------------------------------------------------------------- #
def _knn_dist_sample(Z, k, n_calib, step=1):
    """Pooled genuine kNN (squared L2) distances over a sample of rows.

    Mirrors RAFA._calibrate_pooled exactly: sample rows on the
    stride-ceil(W/step) grid (<= ``n_calib`` rows), take each sampled row's
    ``k`` nearest neighbours over the FULL window matrix (not just the
    sample), drop the self row and non-genuine neighbours (gidx separation
    < W), apply RAFA's mutual within-window dedup, and pool the surviving
    distances. ``Z`` is the exact window matrix RAFA._make_windows
    produces (raw, strided by RAFA.step), so the row set matches.
    """
    W = Z.shape[1]
    M = Z.shape[0]
    thr = int(np.ceil(W / step))  # genuine/dedup separation in ROW units
    grid = np.arange(0, M, thr)
    m = min(max(n_calib, 2), grid.size)
    sel = grid if m == grid.size else grid[np.unique(
        np.linspace(0, grid.size - 1, m).astype(int))]
    sq = (Z ** 2).sum(axis=1)
    D2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    k_eff = min(k, M - 1)
    rows = []
    for j in range(sel.size):
        q = int(sel[j])
        d = D2[q].copy()
        d[q] = np.inf  # Chroma never returns the self row
        kk = np.argpartition(d, k_eff)[:k_eff]
        cand, dd = kk, d[kk]
        # Genuine filter AFTER the top-k fetch (as in
        # RAFA._calibrate_pooled: top-k over ALL rows, then drop self +
        # overlaps, then dedup) — same W separation, in row units here.
        genuine = (cand != q) & (np.abs(cand - q) >= thr)
        rows.append(RAFA._mutual_dedup(cand[genuine], dd[genuine], thr))
    pooled = np.concatenate([dd for _, dd in rows if dd.size])
    return pooled


def test_calibration_matches_brute_force():
    W = 32
    k = 5
    n_calib = 200
    rng = np.random.default_rng(1)
    x = np.cumsum(rng.normal(0, 1, 3000))
    # Calibration is stored on the instance (radius, calib_med,
    # median_s_in_r = median in-radius count over the calibration rows).
    # It runs against the ingested Chroma collection, so the test must
    # mirror fit_chunk: window -> ingest -> calibrate.
    # embeddings=False: this test validates the RAW-window distance path,
    # so the collection must store raw windows (not Time-RCD embeddings).
    d = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=n_calib)
    Z, idx = d._make_windows(x)
    d.ingest_series(Z, idx)
    d._calibrate_pooled(Z, idx)  # stores results on the instance
    radius, med_dist, median_s_in_r = (
        d._radius, d._calib_med, d._median_s_in_r)
    assert radius > 0.0 and np.isfinite(radius)
    assert np.isfinite(med_dist) and med_dist >= 0.0
    assert np.isfinite(median_s_in_r) and median_s_in_r > 0.0

    # k = the calibrated fetch count (RAFA._k_for(M)) — the same k the
    # calibration pooled distances over; squared-L2, same as Chroma.
    d2s = _knn_dist_sample(Z, d._k_calibrated, n_calib, step=d.step)
    # radius = P(radius_percentile*100); default radius_percentile=0.15 -> P15
    pct = d.radius_percentile * 100
    p = float(np.percentile(d2s, pct))
    assert abs(radius / p - 1.0) < 0.02, (radius, p)
    d.close()


# --------------------------------------------------------------------------- #
# 3. Spike detection vs. quiet segments
# --------------------------------------------------------------------------- #
def test_spike_scores_higher_than_quiet():
    W = 32
    t = np.arange(1500)
    series = np.sin(2 * np.pi * t / 20.0) * 2.0
    flat = np.full(400, 5.0)
    series = np.concatenate([series, flat])
    spike_start = len(series)
    series = np.concatenate([series, np.full(50, 80.0)])
    spike = slice(spike_start, spike_start + 50)
    quiet = slice(200, 800)

    d = RAFA(slidingWindow=W, n_neighbors=5).fit(series)
    s = d.decision_scores_
    assert np.median(s[spike]) > np.median(s[quiet]), (
        np.median(s[spike]), np.median(s[quiet]))
    d.close()


# --------------------------------------------------------------------------- #
# 4. Edge cases
# --------------------------------------------------------------------------- #
def test_shorter_than_window_raises():
    W = 16
    x = np.random.default_rng(2).normal(0, 1, W - 1)
    d = RAFA(slidingWindow=W)
    try:
        d.fit(x)
        raised = False
    except ValueError:
        raised = True
    finally:
        d.close()
    assert raised, "expected ValueError for n < W"


def test_too_short_for_window_raises():
    W = 16
    # n = W < 2W => the single window has no genuine (W-separated)
    # neighbour, so calibration cannot run: fit() must raise up front,
    # telling the caller to use a shorter window or a longer series.
    x = np.random.default_rng(3).normal(0, 1, W)
    d = RAFA(slidingWindow=W)
    try:
        d.fit(x)
        raised = False
    except ValueError:
        raised = True
    finally:
        d.close()
    assert raised, "expected ValueError for n < 2W"


def test_min_window_score_selection_boundary():
    d = RAFA(slidingWindow=100)
    try:
        assert d.min_number_windows == 5
        d._set_knn_only_fallback(499)
        assert d._knn_only_fallback
        assert d.slidingWindow == 100
        d._set_knn_only_fallback(500)
        assert not d._knn_only_fallback
        assert d.slidingWindow == 100
    finally:
        d.close()


def test_min_window_fallback_selects_knn_only():
    d = RAFA(slidingWindow=100, use_density=True,
             use_distance_in_radius=True, use_knn_dist=True)
    try:
        d._db = object()
        d._radius = 1.0
        d._calib_med = 2.0
        d._median_s_in_r = 4.0
        s_in_r = np.array([2.0, 4.0])
        med_dist = np.array([2.0, 4.0])
        mean_dist_all = np.array([2.0, 4.0])
        d._score_windows = lambda Z, radius, gidx: (
            s_in_r, med_dist, mean_dist_all)
        Z = np.zeros((2, 100))
        gidx = np.array([0, 100])
        dens = np.maximum(1.0 - s_in_r / 4.0, 0.0)
        dist = np.clip(med_dist / 2.0 - 1.0, 0.0, 1.0)
        knn = np.clip(mean_dist_all / 2.0 - 1.0, 0.0, 1.0)

        d._knn_only_fallback = False
        assert np.allclose(d._score_all_windows(Z, gidx),
                           (dens + dist + knn) / 3.0)
        d._knn_only_fallback = True
        assert np.allclose(d._score_all_windows(Z, gidx), knn)
    finally:
        d.close()


# --------------------------------------------------------------------------- #
# 5. Scoring path vs. brute force
# --------------------------------------------------------------------------- #
def _brute_window_scores(Z, gidx, k, radius, median_count, margin=20):
    """Per-window score = max(0, 1 - count/median_count), brute force.

    Mirrors RAFA._score_windows: fetch the top ``k_fetch`` candidates
    (including self/overlaps), drop non-genuine rows, and count ALL
    remaining genuine neighbours within radius:

        s_in_r_i  = # genuine neighbours within radius (squared L2)
        score_i   = max(0, 1 - s_in_r_i / median_count)

    ``Z`` / ``gidx`` are the exact window rows and GLOBAL start positions
    RAFA._make_windows produces (raw, strided by RAFA.step), so the row
    set and the genuine-ness test (|dt| >= W) match the detector's.
    """
    n = gidx[-1] + Z.shape[1]
    M = Z.shape[0]
    W = Z.shape[1]
    sq = (Z ** 2).sum(axis=1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2.0 * (Z @ Z.T), 0.0)
    # Chroma caps k at the collection size and NEVER returns the self row:
    # it yields the k_fetch nearest NON-self neighbours. Mirror that exactly
    # (self -> inf, then top k_fetch) so the reference candidate pool is
    # identical to the detector's — k_fetch non-self candidates, not k_fetch
    # minus one (argpartition over the full matrix would otherwise include
    # the self row and drop one genuine slot).
    k_fetch = min(k, M - 1)
    d2s = d2.copy()
    np.fill_diagonal(d2s, np.inf)
    part = np.argpartition(d2s, k_fetch, axis=1)[:, :k_fetch]
    cand = part
    cdist = d2[np.arange(M)[:, None], part]
    s_in_r = np.zeros(M)
    pos = np.asarray(gidx)
    for i in range(M):
        # cand[i] = candidate ROW index; convert to GLOBAL positions
        # (gidx) and test genuine-ness there (|dt| >= W), exactly as
        # RAFA._score_windows does with its ingestion IDs.
        candg = pos[cand[i]]
        genuine = (candg != pos[i]) & (np.abs(candg - pos[i]) >= W)
        cc = candg[genuine]
        dd = cdist[i][genuine]
        # radius filter FIRST (mirrors RAFA._score_windows): drop
        # out-of-radius candidates before dedup, so a far candidate can
        # never anchor the dedup and block a near one.
        in_r = dd <= radius
        cc, dd = cc[in_r], dd[in_r]
        # mutual dedup (mirrors RAFA._mutual_dedup): sort by ID, keep a
        # candidate only when it is >= W away from the last kept one
        if cc.size > 1:
            order = np.argsort(cc, kind="stable")
            cc, dd = cc[order], dd[order]
            keep = [0]
            for j in range(1, cc.size):
                if cc[j] - cc[keep[-1]] >= W:
                    keep.append(j)
            cc, dd = cc[keep], dd[keep]
        s_in_r[i] = float(cc.size)
    if median_count < 1e-12:
        return np.ones(M)
    exp_win = np.maximum(1.0 - s_in_r / median_count, 0.0)
    return exp_win


def test_scoring_matches_brute_force():
    # Monotone ramp + small noise: RAW windows of a linear ramp are all
    # distinct (each is shifted by a constant offset), and their pairwise
    # squared-L2 distances are monotone in the offset gap, so HNSW's
    # top-k_fetch candidates match the exact top-k_fetch.
    W = 32
    k = 5
    rng = np.random.default_rng(1)
    x = np.linspace(1.0, 500.0, 1200) + 0.01 * rng.normal(0, 1, 1200)
    # Same calibration fit() computes (n < max_chunk -> one chunk, so its
    # per-chunk window set is exactly this): radius + median in-radius
    # count over the calibration rows (the scoring baseline).
    # step=1: the brute-force reference below builds stride-1 windows.
    # embeddings=False on both: brute-force reference uses raw windows, so
    # the collection must store raw windows (not Time-RCD embeddings).
    proto = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=300, step=1)
    # fit() globally normalizes the series BEFORE windowing (default
    # global_normalize=True), so the manual path must do the same or the
    # calibration radius is on the raw (unnormalized) scale.
    xn = RAFA._global_normalize(x)
    Z, idx = proto._make_windows(xn)
    proto.ingest_series(Z, idx)
    proto._calibrate_pooled(Z, idx)  # stores results on the instance
    radius, median_s_in_r = proto._radius, proto._median_s_in_r
    d = RAFA(slidingWindow=W, n_neighbors=k, calib_samples=300, step=1,
             use_distance_in_radius=False).fit(x)
    # k = the calibrated fetch count (RAFA._k_for(M)): the SAME k the
    # detector's scoring path used to fetch candidates.
    expected = _brute_window_scores(Z, idx, d._k_calibrated, radius,
                                    median_s_in_r)
    # Fold window scores onto the timeline exactly as RAFA.fit does:
    # COVERAGE mode — each window's score is averaged over all W timesteps
    # it covers ([start, start+W)); out[t] = mean score of the windows
    # covering t. Uncovered tail timesteps (if any) are filled from the
    # nearest covered neighbour.
    n = len(x)
    gidx = np.asarray(idx, dtype=np.int64)
    win_score = np.asarray(expected, dtype=np.float64)
    total = np.zeros(n + 1)
    count = np.zeros(n + 1)
    np.add.at(total, gidx, win_score)
    np.add.at(total, np.minimum(gidx + W, n), -win_score)
    np.add.at(count, gidx, 1.0)
    np.add.at(count, np.minimum(gidx + W, n), -1.0)
    total = np.cumsum(total)[:n]
    count = np.cumsum(count)[:n]
    out = np.zeros(n)
    covered = count > 0
    out[covered] = total[covered] / count[covered]
    if not covered.all():
        idx_c = np.where(covered)[0]
        out = np.interp(np.arange(n), idx_c, out[idx_c])
    exp_tl = out
    got = d.decision_scores_
    diff = np.abs(got - exp_tl)
    assert diff.max() < 0.1, f"max diff {diff.max()}"
    assert diff.mean() < 0.05, f"mean diff {diff.mean()}"
    d.close()


# --------------------------------------------------------------------------- #
# 6. PCA ratio basis
# --------------------------------------------------------------------------- #
def test_pca_ratio_uses_embedding_width():
    class SliceFT:
        def __init__(self, width):
            self.width = width
            self.calls = []

        def embed(self, Z):
            Z = np.asarray(Z)
            self.calls.append(Z.shape)
            return Z[:, :self.width]

    d = RAFA(slidingWindow=200, embeddings=True,
             enable_pca=True, pca_ratio=0.5)
    fake = SliceFT(8)
    d._ft = fake
    try:
        Z = np.random.default_rng(4).normal(0, 1, (10, 200))
        transform, transformed = d.pca_calibration(Z)
        assert d._pca.n_components == 4
        assert transformed.shape == (10, 4)
        assert transform(Z[:2]).shape == (2, 4)
        assert fake.calls == [(10, 200), (2, 200)]
    finally:
        d.close()


def test_pca_ratio_uses_window_width_without_embeddings():
    d = RAFA(slidingWindow=6, embeddings=False,
             enable_pca=True, pca_ratio=0.5)
    try:
        # Two flattened channels: feature width 12 must not replace W=6.
        Z = np.random.default_rng(5).normal(0, 1, (20, 12))
        _, transformed = d.pca_calibration(Z)
        assert d._pca.n_components == 3
        assert transformed.shape == (20, 3)
    finally:
        d.close()


# --------------------------------------------------------------------------- #
# 7. Low-weight PCA auxiliary score
# --------------------------------------------------------------------------- #
def test_low_weight_calibration_and_formula():
    d = RAFA(slidingWindow=4, embeddings=False, low_weight_pca=True,
             pca_ratio=0.5, low_weight_quantile=0.95,
             use_density=False, use_distance_in_radius=False,
             use_knn_dist=False)
    try:
        Z = np.random.default_rng(6).normal(0, 1, (8, 4))
        _, transformed = d.pca_calibration(Z)
        assert d._pca.n_components_ == 4
        assert d._low_weight_count == 2
        assert transformed.shape == (8, 4)
        magnitudes = d._low_component_magnitude(
            transformed, d._low_weight_count)
        median = np.median(magnitudes)
        upper = np.quantile(magnitudes, 0.95)
        assert d._low_weight_median == median
        assert d._low_weight_upper == upper
        expected = np.clip((magnitudes - median) / (upper - median), 0, 1)
        assert np.allclose(d._low_weight_score(Z), expected)
        assert d._query_space(Z) is Z
        assert not d.use_density
    finally:
        d.close()


def test_low_weight_score_uses_lowest_components():
    d = RAFA(slidingWindow=4, low_weight_pca=True)
    try:
        d._pca_transform = lambda Z: np.array([
            [99, 99, 2, 2],
            [99, 99, 4, 4],
            [99, 99, 3, 3],
            [99, 99, 0, 0],
        ], dtype=float)
        d._low_weight_count = 2
        d._low_weight_median = 2.0
        d._low_weight_upper = 4.0
        Z = np.zeros((4, 4))
        assert np.allclose(d._low_weight_score(Z), [0, 1, 0.5, 0])
    finally:
        d.close()


def test_low_weight_only_ingests_raw_windows():
    d = RAFA(slidingWindow=2, step=1, low_weight_pca=True,
             pca_ratio=0.5, use_density=False,
             use_distance_in_radius=False, use_knn_dist=False)
    captured = {}
    try:
        d.ingest_series = lambda Z, gidx: captured.update(
            Z=Z.copy(), gidx=gidx.copy())
        d._calibrate_pooled = lambda Z, gidx: None
        d._score_all_windows = lambda Z, gidx: np.zeros(len(gidx))
        X = np.arange(8, dtype=float)
        timeline = d.fit_chunk(X)
        expected, _ = d._make_windows(X)
        assert np.allclose(captured["Z"], expected)
        assert timeline.shape == X.shape
    finally:
        d.close()


def test_low_weight_only_skips_existing_score_fallback():
    d = RAFA(slidingWindow=100, low_weight_pca=True,
             use_density=False, use_distance_in_radius=False,
             use_knn_dist=False)
    try:
        assert not d.use_density
        d._db = object()
        d._radius = 1.0
        d._calib_med = 2.0
        d._median_s_in_r = 4.0
        d._score_windows = lambda Z, radius, gidx: (
            np.array([2.0, 4.0]), np.array([2.0, 4.0]),
            np.array([2.0, 4.0]))
        d._low_weight_score = lambda Z: np.array([0.25, 0.75])
        d._knn_only_fallback = True
        Z = np.zeros((2, 100))
        gidx = np.array([0, 100])
        assert np.allclose(d._score_all_windows(Z, gidx), [0.25, 0.75])
    finally:
        d.close()


def test_low_weight_wrapper_smoke():
    from TSB_AD.model_wrapper import run_RAFA_all

    hp = {
        "slidingWindow": 100,
        "n_neighbors": 100,
        "radius_percentile": 0.4,
        "calib_samples": 1000,
        "margin": 20,
        "k_min": 200,
        "step": 25,
        "n_jobs": 1,
        "use_density": False,
        "use_distance_in_radius": False,
        "use_knn_dist": False,
        "global_normalize": True,
        "embeddings": False,
        "enable_pca": False,
        "low_weight_pca": True,
        "low_weight_quantile": 0.95,
        "pca_ratio": 0.1,
    }
    rng = np.random.default_rng(11)
    t = np.arange(1200)
    data = (np.sin(2 * np.pi * t / 40) +
            0.05 * rng.normal(0, 1, len(t)))[:, None]
    data[600:610, 0] += 5.0
    scores = np.asarray(run_RAFA_all(data, **hp)).ravel()
    assert scores.shape == (len(data),)
    assert np.isfinite(scores).all()
    assert scores.min() >= 0.0 and scores.max() <= 1.0
    assert scores.std() > 0.0


def test_low_weight_defaults_and_mode_validation():
    d = RAFA(low_weight_pca=True)
    try:
        assert d.pca_ratio == 0.1
        assert d.low_weight_quantile == 0.95
    finally:
        d.close()

    for kwargs in ({"enable_pca": True, "low_weight_pca": True},
                   {"low_weight_pca": True, "low_weight_quantile": 0.5}):
        try:
            RAFA(**kwargs)
            raised = False
        except ValueError:
            raised = True
        assert raised, kwargs


def _run_all():
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} RAFA tests passed.")


if __name__ == "__main__":
    _run_all()

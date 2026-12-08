"""The spot annotation (GIAnT-Python#51 follow-up).

Spots of linked sources, their tests and labels, and the annotation collect writes.
"""

import json
import warnings
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster import spots as sp
from giant_python.extraction.raster.alignment import TrialWarp
from giant_python.models.params import SiloParams
from giant_python.pipeline import silo
from giant_python.pipeline.silo_session import SiloSession
from giant_python.pipeline.silo_spots import SummaryWarp, read_spots

from .test_raster_silo_stages import (  # noqa: F401  (fixture)
    EX,
    PARAMS,
    fake,
    make_session,
    seeds_file,
)


def test_link_groups() -> None:
    """Single linkage within link_px; sources without a position alone."""
    rc = np.array([[0, 0], [0, 2], [0, 4.2], [10, 10], [np.nan, np.nan], [30, 30]])
    lab = sp.link_groups(rc, 2.5)
    assert lab[0] == lab[1] == lab[2]  # a chain links
    assert len({lab[0], lab[3], lab[4], lab[5]}) == 4
    assert lab.max() == 3
    assert sp.link_groups(np.zeros((0, 2)), 2.5).size == 0


def test_event_train_corr() -> None:
    """Shared events correlate; independent ones do not; one train: NaN."""
    rng = np.random.default_rng(0)
    a = (rng.random(5000) < 0.01).astype(float)
    b = (rng.random(5000) < 0.01).astype(float)
    assert sp.event_train_corr(np.stack([a, a * 0.5])) == pytest.approx(1.0)
    assert abs(sp.event_train_corr(np.stack([a, b]))) < 0.1
    assert np.isnan(sp.event_train_corr(a[None]))


def _movie(
    pos: Sequence[tuple[float, float]],
    n: int = 600,
    rate: float = 0.03,
    amp: float = 40.0,
    noise: float = 2.0,
    seed: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a 15 x 15 window of Gaussian events and white noise.

    The events (sigma 1.4) are at positions pos (one drawn per event).

    Parameters
    ----------
    pos : sequence of (float, float)
        Positions (row, col) the events are drawn from.
    n : int
        Number of frames.
    rate : float
        Chance of an event per frame.
    amp : float
        Amplitude of an event.
    noise : float
        Standard deviation of the white noise.
    seed : int
        Seed of the random generator.

    Returns
    -------
    x : np.ndarray
        (frames, pixels) movie.
    rr, cc : np.ndarray
        Row and column of each pixel.
    frames : np.ndarray
        The event frames.
    """
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.arange(15.0), np.arange(15.0), indexing="ij")
    rr, cc = rr.ravel(), cc.ravel()
    x = rng.normal(0, noise, (n, rr.size))
    frames = np.flatnonzero(rng.random(n) < rate)
    frames = frames[np.r_[True, np.diff(frames) > 4]]
    frames = frames[(frames > 2) & (frames < n - 3)]
    for f in frames:
        p = pos[rng.integers(len(pos))]
        g = np.exp(-((rr - p[0]) ** 2 + (cc - p[1]) ** 2) / (2 * 1.4**2))
        x[f] += amp * g
        x[f + 1] += amp * 0.6 * g
    return x, rr, cc, frames


def test_localize_events_finds_and_places_events() -> None:
    """Strong events are found at their frames and placed within a fraction of a pixel.

    Weak noise yields none.
    """
    x, rr, cc, frames = _movie([(7.3, 6.6)])
    ev = sp.localize_events(x, rr, cc, (7.0, 7.0), 4.0, sp.SpotSettings())
    assert ev["frame"].size >= 0.9 * frames.size
    assert np.median(np.abs(ev["r"] - 7.3)) < 0.15
    assert np.median(np.abs(ev["c"] - 6.6)) < 0.15
    assert (ev["se_r"] > 0).all() and (ev["snr"] >= 6).all()
    quiet, _, _, _ = _movie([(7.3, 6.6)], amp=0.0)
    none = sp.localize_events(quiet, rr, cc, (7, 7), 4.0, sp.SpotSettings())
    assert none["frame"].size <= 2


def test_mixture_fit_counts_clusters() -> None:
    """Two clusters 3 px apart give K = 2; one cluster K = 1."""
    rng = np.random.default_rng(2)
    n = 80
    S = sp.error_cov(np.full(n, 0.2), np.full(n, 0.2))
    one = rng.normal([5, 5], 0.45, (n, 2))
    best, fits = sp.mixture_fit(one, S, (5, 5))
    assert best.K == 1 and fits[0].K == 1
    two = np.r_[
        rng.normal([5, 3.5], 0.45, (n // 2, 2)),
        rng.normal([5, 6.5], 0.45, (n // 2, 2)),
    ]
    best, _ = sp.mixture_fit(two, S, (5, 5))
    assert best.K == 2
    assert np.sort(best.means[:, 1]) == pytest.approx([3.5, 6.5], abs=0.4)


def test_separation_power() -> None:
    """Points far apart are always resolved; one point never is."""
    n = 60
    S = sp.error_cov(np.full(n, 0.2), np.full(n, 0.2))
    far = sp.separation_power([[5, 3], [5, 7]], S, 0.0, (5, 5), n_sim=6)
    near = sp.separation_power([[5, 5], [5, 5.05]], S, 0.0, (5, 5), n_sim=6)
    assert far == 1.0 and near <= 0.34
    assert np.isnan(sp.separation_power([[5, 5]], S, 0.0, (5, 5)))


def test_event_test_and_labels() -> None:
    """The event test on canvas positions, and the labels' precedence."""
    st = sp.SpotSettings(n_sim=6)
    rng = np.random.default_rng(3)
    n = 60
    src = np.array([[10.0, 9.0], [10.0, 11.0]])
    ev = {
        "r": np.r_[rng.normal(10, 0.3, n), 50.0],  # one event far away: left out
        "c": np.r_[rng.normal(9, 0.3, n // 2), rng.normal(11, 0.3, n // 2), 50.0],
        "se_r": np.full(n + 1, 0.15),
        "se_c": np.full(n + 1, 0.15),
    }
    t = sp.event_test(ev, src, st)
    assert t["n_events"] == n and t["K"] == 2
    assert sp.spot_label(2, 0.05, t, st) == "close_pair"
    few = sp.event_test({k: v[:5] for k, v in ev.items()}, src, st)
    assert few == {"n_events": 5}
    assert sp.spot_label(2, 0.05, few, st) == "undecided"
    assert sp.spot_label(2, 0.5, few, st) == "merge"
    assert sp.spot_label(1, 0.9, t, st) == "single"
    compact = {"K": 1, "cloud_major": 0.3, "power": 0.1}
    assert sp.spot_label(2, 0.0, compact, st) == "merge"
    wide = {"K": 1, "cloud_major": 0.8, "power": 0.9}
    assert sp.spot_label(2, 0.0, wide, st) == "continuum"
    assert sp.spot_label(2, 0.0, dict(wide, power=0.5), st) == "undecided"


def test_summary_warp_matches_the_plan() -> None:
    """The maps a summary records give the plan's warp.

    The warp is rigid, affine or patchwise (its displacement field sampled
    on the canvas).
    """
    a = np.array([[[1.0, 0, 0.5], [0, 1, -1.0]], [[1.0, 0.02, 0], [0, 0.98, 2]]])
    w = TrialWarp(a)
    sw = SummaryWarp(a)
    r, c = np.array([3.2, 10.0]), np.array([4.5, 7.25])
    for t in range(2):
        np.testing.assert_allclose(sw.coords(t, r, c), w.coords(t, r, c))
    rr, cc = np.meshgrid(np.arange(20.0), np.arange(30.0), indexing="ij")
    field = np.stack([0.1 * rr, -0.05 * cc])[None]  # (1, 2, rows, cols)
    sw = SummaryWarp(np.zeros((1, 2, 3)), field)
    got = sw.coords(0, np.array([4.0, 9.5]), np.array([3.0, 12.25]))
    np.testing.assert_allclose(got[0], [4.4, 9.5 * 1.1])
    np.testing.assert_allclose(got[1], [3.0 * 0.95, 12.25 * 0.95])


def test_collect_writes_the_annotation(tmp_path: Path, fake: None) -> None:  # noqa: F811
    """Every run's summary gets each kept source's spot and each spot's label.

    With empty movies the event test is skipped (a warning) and the spots
    keep the correlation test; silo-spots writes it again.
    """
    table = make_session(tmp_path / "s")
    params = SiloParams(min_kinetic_score=0.0, spot_link_px=4.0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        silo.run_silo(table, params, EX, seeds_file=seeds_file(tmp_path))
    session = SiloSession.open(table)
    summary = session.out_dir / "experiment_summary.h5"
    for d in (1, 2):
        a = read_spots(summary, d)
        with h5py.File(summary, "r") as f:
            n_kept = f[f"Path{d}/sources/spatial/coords"].shape[1]
        assert a["spot_id"].size == n_kept
        assert a["n_sources"].sum() == n_kept
        assert set(a["label"]) <= set(sp.LABELS)
        assert a["settings"]["link_px"] == 4.0
        multi = a["n_sources"] >= 2
        assert multi.any()  # sources (6, 7) and (8, 9) are linked at 4 px
        assert (a["label"][~multi] == "single").all()
        assert (a["label"][multi] != "single").all()
        assert (a["n_events"][multi] == 0).all()  # no movie to test
    assert any("event test skipped" in str(x.message) for x in w)
    # again from the summary alone
    from giant_python.pipeline.silo_spots import annotate_spots

    with h5py.File(summary, "a") as f:
        del f["Path1/sources/spots"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = annotate_spots(session, params)
    assert read_spots(summary, 1) is not None and "seconds" in report
    with h5py.File(summary, "r") as f:
        labels = json.loads(f["Path1/sources/spots"].attrs["labels"])
    assert tuple(labels) == sp.LABELS


def test_spot_params() -> None:
    """Defaults and checks of the spot settings."""
    p = SiloParams()
    assert (p.spot_link_px, p.spot_split_corr, p.spot_min_power) == (
        2.5,
        0.3,
        0.8,
    )
    assert p.spot_event_test and p.spot_compact_px == 0.45
    for bad in (
        {"spot_link_px": 0},
        {"spot_split_corr": 1.5},
        {"spot_min_events": 2.5},
        {"spot_event_test": "yes"},
        {"spot_min_power": -0.1},
        {"spot_min_events": 4},  # a cloud's fit takes 5
    ):
        with pytest.raises(ValueError):
            SiloParams(**bad)
    assert PARAMS.spot_event_test


def test_event_tests_in_a_pool_agree() -> None:
    """Event tests in spawned workers give the serial results.

    One seed per spot.
    """
    from giant_python.pipeline.silo_spots import _event_tests, _pool

    rng = np.random.default_rng(5)
    st = sp.SpotSettings(n_sim=4)
    jobs = []
    for g in range(4):
        n = 40
        ev = {
            "r": rng.normal(10, 0.5, n),
            "c": rng.normal(10, 0.5, n),
            "se_r": np.full(n, 0.2),
            "se_c": np.full(n, 0.2),
        }
        jobs.append((ev, np.array([[10.0, 9.0], [10.0, 11.0]]), st, g))
    serial = _event_tests(jobs, None)
    pool = _pool(2)
    try:
        parallel = _event_tests(jobs, pool)
    finally:
        pool.shutdown()
    assert parallel == serial
    assert _pool(1) is None


def test_few_events_are_not_fitted() -> None:
    """Fewer than MIN_FIT_EVENTS events give no cloud.

    That holds whatever min_events says.
    """
    st = sp.SpotSettings(min_events=1, n_sim=4)
    one = {"r": [10.0], "c": [10.0], "se_r": [0.2], "se_c": [0.2]}
    src = np.array([[10.0, 9.5], [10.0, 10.5]])
    assert sp.event_test(one, src, st) == {"n_events": 1}


def test_tiff_and_hdf5_pixels_agree(tmp_path: Path) -> None:
    """A movie's pixels read from a TIFF (page by page) and from HDF5 are the same.

    They are NaN outside the image.
    """
    import tifffile

    from giant_python.pipeline.silo_spots import _read_pixels

    rng = np.random.default_rng(6)
    pages = rng.random((8, 5, 7)).astype(np.float32)  # (pages, cols, rows)
    tif = tmp_path / "m.tif"
    tifffile.imwrite(tif, pages)
    h5 = tmp_path / "m.h5"
    with h5py.File(h5, "w") as f:
        f["movie"] = pages
    rows = np.array([0, 3, 6, 7, -1])
    cols = np.array([0, 4, 2, 1, 1])
    a = _read_pixels(tif, 2, 1, rows, cols)
    b = _read_pixels(h5, 2, 1, rows, cols)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (4, 5) and np.isnan(a[:, 3:]).all()
    np.testing.assert_array_equal(a[:, 1], pages[1::2, 4, 3])
    assert _read_pixels(tif, 2, 1, rows, cols, n_frames=2).shape == (2, 5)


@pytest.mark.parametrize(
    "layout",
    ["gzip, a page per chunk", "gzip, 4 pages per chunk", "contiguous"],
)
def test_hdf5_pixels_over_several_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Frames read over several blocks are the frames' pixels.

    The frames are read from one page per frame or from the activity
    channel's page of several. Only the frames' own pages are read where
    each page is its own chunk (as the registered movies are stored
    deflated); contiguous movies and chunks of several pages are read in
    blocks of every page.
    """
    from giant_python.pipeline import silo_spots

    monkeypatch.setattr(silo_spots, "_BLOCK", 4)
    rng = np.random.default_rng(7)
    pages = rng.random((3 * 11, 5, 7)).astype(np.float32)
    h5 = tmp_path / "m.h5"
    opts = {
        "gzip, a page per chunk": {"chunks": (1, 5, 7), "compression": "gzip"},
        "gzip, 4 pages per chunk": {"chunks": (4, 5, 7), "compression": "gzip"},
        "contiguous": {},
    }[layout]
    with h5py.File(h5, "w") as f:
        f.create_dataset("data", data=pages, **opts)
    single, blocks = [], []
    read_direct, getitem = h5py.Dataset.read_direct, h5py.Dataset.__getitem__

    def spy_direct(
        self: h5py.Dataset,
        dest: np.ndarray,
        source_sel: slice | None = None,
        dest_sel: slice | None = None,
    ) -> None:
        """Record the pages read one at a time.

        Parameters
        ----------
        self : h5py.Dataset
            The dataset read.
        dest : np.ndarray
            Array to read into.
        source_sel : slice, optional
            Pages to read; it must be a single page.
        dest_sel : slice, optional
            Where to put them in dest.

        Returns
        -------
        None
            The result of the original read_direct.
        """
        assert source_sel.stop == source_sel.start + 1
        single.append(source_sel.start)
        return read_direct(self, dest, source_sel, dest_sel)

    def spy_get(self: h5py.Dataset, key: slice) -> np.ndarray:
        """Record the blocks of pages read.

        Parameters
        ----------
        self : h5py.Dataset
            The dataset read.
        key : slice
            Pages to read.

        Returns
        -------
        np.ndarray
            The pages, as the original ``__getitem__`` reads them.
        """
        blocks.append((key.start, key.stop))
        return getitem(self, key)

    monkeypatch.setattr(h5py.Dataset, "read_direct", spy_direct)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy_get)
    rows = np.array([0, 3, 6, 7, -1])
    cols = np.array([0, 4, 2, 1, 1])
    inside = np.array([True, True, True, False, False])
    for ppf, page0, n in ((3, 2, None), (3, 0, 9), (1, 0, 30)):
        single.clear()
        blocks.clear()
        got = silo_spots._read_pixels(h5, ppf, page0, rows, cols, n)
        frames = pages[page0::ppf][: (n or pages.shape[0] // ppf)]
        assert got.shape == (frames.shape[0], 5)
        np.testing.assert_array_equal(got[:, inside], frames[:, cols[inside], rows[inside]])
        assert np.isnan(got[:, ~inside]).all()
        n_f = frames.shape[0]
        if ppf > 1 and layout == "gzip, a page per chunk":
            assert single == [page0 + k * ppf for k in range(n_f)]
            assert not blocks
        else:
            step = 4 * ppf
            assert not single
            assert blocks == [(a, min(a + step, n_f * ppf)) for a in range(0, n_f * ppf, step)]


def test_missing_movies_warn() -> None:
    """Trials to test without a movie are named in a warning."""
    from giant_python.pipeline.silo_spots import _spot_events

    class _Session:
        """Two kept trials, no movies."""

        n_trials = 2
        keep = np.ones((1, 2), bool)

        def movie(self, d: int, t: int) -> None:
            """No movie."""
            return

    warp = SummaryWarp(np.tile(np.eye(2, 3), (2, 1, 1)))
    spots = [{"g": 0, "center": np.array([5.0, 5.0]), "extent": 1.0}]
    st = sp.SpotSettings()
    with pytest.warns(UserWarning, match=r"trials \[1, 2\] have no"):
        ev = _spot_events(_Session(), PARAMS, st, 0, warp, spots, None, False)
    assert ev[0]["r"].size == 0


def test_event_corr_uses_the_activity_channel(tmp_path: Path) -> None:
    """The summary keeps physical channels.

    The correlation is the activity channel's.
    """
    from giant_python.pipeline.silo_spots import _annotate_path

    rng = np.random.default_rng(7)
    n = 4000
    shared = (rng.random(n) < 0.02).astype(float)
    ev = np.zeros((n, 2, 2))  # (frames, channels, kept sources)
    ev[:, 0, 0] = (rng.random(n) < 0.02).astype(float)
    ev[:, 0, 1] = (rng.random(n) < 0.02).astype(float)
    ev[:, 1, 0] = shared
    ev[:, 1, 1] = shared
    summary = tmp_path / "experiment_summary.h5"
    with h5py.File(summary, "w") as f:
        f["Path1/sources/spatial/coords"] = np.array([[0.0, 0.0], [5.0, 5.0], [5.0, 6.5]])
        f["Path1/sources/temporal/events"] = ev
    st = sp.SpotSettings()
    for ch, label in ((2, "merge"), (1, "undecided")):
        params = SiloParams(activity_channel=ch, spot_event_test=False)
        _annotate_path(None, params, st, summary, 0, None, None, False, None)
        assert list(read_spots(summary, 1)["label"]) == [label]


def test_truncated_files_are_refused(tmp_path: Path) -> None:
    """A baseline (or movie) without every frame asked for is an error.

    The frames are not left unfilled.
    """
    import tifffile

    from giant_python.pipeline.silo_spots import _read_pixels

    pages = np.ones((6, 5, 7), np.float32)
    h5 = tmp_path / "b.h5"
    with h5py.File(h5, "w") as f:
        f["baseline"] = pages
    tif = tmp_path / "b.tif"
    tifffile.imwrite(tif, pages)
    for path in (h5, tif):
        assert _read_pixels(path, 1, 0, [1], [1], n_frames=6).shape == (6, 1)
        with pytest.raises(ValueError, match="too few"):
            _read_pixels(path, 1, 0, [1], [1], n_frames=7)


def test_reannotation_uses_the_recorded_run(tmp_path: Path) -> None:
    """Silo-spots reads the run's own activity channel.

    It annotates the paths the summary has (here only Path2).
    """
    from giant_python.pipeline.silo_spots import annotate_spots

    rng = np.random.default_rng(8)
    n = 4000
    shared = (rng.random(n) < 0.02).astype(float)
    ev = np.zeros((n, 2, 2))
    ev[:, 0] = (rng.random((n, 2)) < 0.02).astype(float)
    ev[:, 1, 0] = shared
    ev[:, 1, 1] = shared
    summary = tmp_path / "experiment_summary.h5"
    with h5py.File(summary, "w") as f:
        f["Path2/sources/spatial/coords"] = np.array([[0.0, 0.0], [5.0, 5.0], [5.0, 6.5]])
        f["Path2/sources/temporal/events"] = ev
        f["params/activityChannel"] = np.array([[2.0]])
        f["params/baselineMode"] = np.array([b"fit"])
        f["params/localizationBaseline"] = np.array([b"median"])

    class _Session:
        """The summary's folder; no movies."""

        out_dir = tmp_path
        n_paths = 2

    params = SiloParams(spot_event_test=False)  # activity channel 1
    report = annotate_spots(_Session(), params)
    assert read_spots(summary, 1) is None
    assert list(read_spots(summary, 2)["label"]) == ["merge"]
    assert report["Path2"]["merge"] == 1

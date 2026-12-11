"""The raster layout files of the F0 network's simulator."""

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from giant_python.export import f0_layout
from giant_python.export.f0_layout import (
    HEIGHT_BINS,
    SPLIT_BINS,
    export_layouts,
    layout_path,
    pulse_statistics,
    read_layout,
    reference_frames,
    slot_statistics,
)
from giant_python.io.hdf5 import save_struct_h5
from giant_python.io.slap2_raster import (
    INVALID_SAMPLE,
    RasterLayout,
    read_raster_samples,
)
from giant_python.registration import multiroi
from giant_python.registration.stats.gain import next_slots

from ..registration.synthetic import make_layout, online_offsets, write_recording

MOVIE = "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"

Registered = tuple[RasterLayout, Path, Path]
"""The layout of a registered synthetic trial, its trial table and its folder."""


def _table(tmp_path: Path, dat: Path, last: float = 3000.0) -> Path:
    """Write a one-trial trial table of the recording dat.

    Returns
    -------
    Path
        The path of the written trial table.
    """
    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[dat.name]], dtype=object),
            "epoch": np.array([[1.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": {
                "first_line": np.array([[1.0]]),
                "last_line": np.array([[last]]),
            },
        },
    )
    return table


@pytest.fixture(scope="module")
def registered(tmp_path_factory: pytest.TempPathFactory) -> Registered:
    """Register a synthetic trial (moving scene, some invalid samples).

    Gives the layout, its trial table and its output folder.

    Returns
    -------
    Registered
        The layout, its trial table and its output folder, as (layout, table, root).
    """
    from giant_python.pipeline.register import register_multiroi

    root = tmp_path_factory.mktemp("layout")
    layout = make_layout(root / "synthetic_DMD1-TRIAL000001.dat", 1400)
    write_recording(layout, invalid=0.02)
    table = _table(root, Path(layout.files[0]))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(multiroi, "raster_layout", lambda path: layout)
        register_multiroi(
            table,
            {"maxshift": 5, "compensate_online": False},
            execution={"device": "cpu", "max_workers": 1},
            stats=False,
        )
    return layout, table, root


@pytest.fixture
def patched(registered: Registered, monkeypatch: pytest.MonkeyPatch) -> Registered:
    """Serve the recording's layout to the exporter.

    Returns
    -------
    Registered
        The registered fixture's value, unchanged.
    """
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: registered[0])
    return registered


def _movie(path: Path, n_channels: int) -> np.ndarray:
    """Read a registered movie as (channels, frames, rows, cols).

    Returns
    -------
    np.ndarray
        The movie's pages, reshaped and transposed to (channels, frames, rows, cols).
    """
    with h5py.File(path, "r") as f:
        pages = f[next(iter(f.keys()))][()]
    pages = pages.reshape(-1, n_channels, *pages.shape[1:])
    return np.swapaxes(pages, -1, -2).transpose(1, 0, 2, 3)


def test_file_reproduces_the_registered_movie(patched: Registered, tmp_path: Path) -> None:
    """Frames formed from the file and its slots' raw samples are registration's.

    Missing pixels included.
    """
    layout, table, root = patched
    out = tmp_path / "layouts"
    res = export_layouts(table, out)
    assert [r["error"] for r in res] == [None]
    lay = read_layout(out / "E1T1DMD1_F0LAYOUT.h5")
    at = lay["attrs"]
    assert at["path"] == 1 and at["trial"] == 1 and not at["compensated"]
    assert at["lines_per_cycle"] == layout.lines_per_cycle
    assert at["margin"] == 5
    c0, n = at["cycle0"], at["n_cycles"]
    raw = read_raster_samples(layout, (c0, c0 + n), mask_unlit=at["unlit_masked"])
    samples = raw[:, lay["slots/index"]]
    movie = _movie(root / "motion_correction" / MOVIE, at["num_channels"])
    assert movie.shape[1] == lay["frames/lines"].size
    frames = np.r_[0, 1, 7, 40, movie.shape[1] - 1]
    got = reference_frames(lay, samples, frames)
    want = movie[:, frames]
    assert got.shape == want.shape
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.isfinite(want).mean() > 0.2
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-4, equal_nan=True)


def test_slots_and_their_statistics(patched: Registered, tmp_path: Path) -> None:
    """The file's slots are the window's, with their means and zeros."""
    layout, table, _ = patched
    export_layouts(table, tmp_path)
    lay = read_layout(tmp_path / "E1T1DMD1_F0LAYOUT.h5")
    at = lay["attrs"]
    idx = lay["slots/index"]
    # every slot of the raster block is in the window (one plane)
    assert idx.size == layout.slot_line.size
    assert np.array_equal(lay["slots/line"], layout.slot_line[idx])
    rows = (layout.slot_pixel[idx] - 1) // layout.n_cols - at["window_row0"]
    cols = (layout.slot_pixel[idx] - 1) % layout.n_cols - at["window_col0"]
    assert np.array_equal(lay["pixels/row"][lay["slots/pixel"]], rows)
    assert np.array_equal(lay["pixels/col"][lay["slots/pixel"]], cols)
    nxt = lay["slots/next"]
    has = nxt >= 0
    # the synthetic lines visit their pixels in random order: only some
    # consecutive samples are neighbouring pixels and share pulses
    assert 0 < has.sum() < 0.5 * has.size
    step_r = np.abs(rows[nxt[has]] - rows[has])
    step_c = np.abs(cols[nxt[has]] - cols[has])
    assert step_r.max() <= 1 and step_c.max() <= 1
    assert np.array_equal(lay["slots/line"][nxt[has]], lay["slots/line"][has])
    assert np.array_equal(lay["slots/pos"][nxt[has]], lay["slots/pos"][has] + 1)
    c0, n = at["cycle0"], at["n_cycles"]
    raw = read_raster_samples(layout, (c0, c0 + n))[:, idx].astype(float)
    ok = raw != INVALID_SAMPLE
    mean = np.where(ok, raw, 0).sum(2) / ok.sum(2)
    np.testing.assert_allclose(lay["slots/mean"], mean, rtol=1e-6)
    zero = (ok & (raw == 0)).sum(2) / ok.sum(2)
    np.testing.assert_allclose(lay["slots/zero_share"], zero, atol=1e-6)
    np.testing.assert_allclose(lay["slots/valid_share"], ok.mean(2), atol=1e-6)
    assert 0.97 < lay["slots/valid_share"].mean() < 0.99


def test_existing_files_are_kept_and_selection(patched: Registered, tmp_path: Path) -> None:
    """A second run keeps the file; --overwrite and the selection."""
    from giant_python.cli import main

    _, table, _ = patched
    args = ["export-f0-layout", str(table), "--out", str(tmp_path)]
    assert main(args) == 0
    out = tmp_path / "E1T1DMD1_F0LAYOUT.h5"
    stamp = out.stat().st_mtime_ns
    assert main(args) == 0
    assert out.stat().st_mtime_ns == stamp
    assert main(args + ["--overwrite"]) == 0
    assert out.stat().st_mtime_ns != stamp
    assert export_layouts(table, tmp_path / "none", trials=[2]) == []
    assert layout_path("a/E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif") == Path(
        "a/E1T1DMD1_F0LAYOUT.h5"
    )
    assert layout_path("a/movie.h5") == Path("a/movie_F0LAYOUT.h5")


def test_missing_alignment_and_old_versions(patched: Registered, tmp_path: Path) -> None:
    """A trial without its alignment file fails.

    Other versions are refused.
    """
    from giant_python.cli import main

    _, table, _ = patched
    moved = ["--out", str(tmp_path), "--moco", str(tmp_path / "moved")]
    assert main(["export-f0-layout", str(table)] + moved) == 1
    assert not (tmp_path / "E1T1DMD1_F0LAYOUT.h5").exists()
    export_layouts(table, tmp_path)
    out = tmp_path / "E1T1DMD1_F0LAYOUT.h5"
    with h5py.File(out, "r+") as f:
        f.attrs["layout_version"] = 0
    with pytest.raises(ValueError, match="layout version"):
        read_layout(out)


def test_compensated_registration_is_reproduced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A registration that undid the online correction is reproduced.

    The file holds the lines' offsets and the frames' own, and frames formed
    from it, every sample moved by its line's offset, are registration's.
    """
    from giant_python.pipeline.register import register_multiroi

    layout = make_layout(tmp_path / "comp_DMD1-TRIAL000001.dat", 500)
    x, _, y_dmd = online_offsets(layout.total_lines)
    write_recording(layout, seed=6, online=(x, _, y_dmd))
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    table = _table(tmp_path, Path(layout.files[0]), last=2000.0)
    register_multiroi(
        table,
        {"maxshift": 5, "compensate_online": True},
        execution={"device": "cpu", "max_workers": 1},
        stats=False,
    )
    res = export_layouts(table, tmp_path / "out")
    assert [r["error"] for r in res] == [None]
    lay = read_layout(tmp_path / "out" / "E1T1DMD1_F0LAYOUT.h5")
    at = lay["attrs"]
    assert at["compensated"] and at["layout_version"] == 4
    assert list(at["y_lead"]) == [2, 6]
    p, c0, n = at["lines_per_cycle"], at["cycle0"], at["n_cycles"]
    # the offsets of the lines of the file's cycles: x as the header has
    # it, y as it was on the DMD
    lines = slice(c0 * p, (c0 + n) * p)
    assert lay["lines/x"].shape == (n * p,)
    np.testing.assert_array_equal(lay["lines/x"], x[lines])
    np.testing.assert_array_equal(lay["lines/y_eff"], y_dmd[lines])
    assert np.unique(lay["lines/x"]).size > 1
    assert np.unique(lay["lines/y_eff"]).size > 1
    ref = lay["frames/ref_xy"]
    assert ref.shape == (lay["frames/lines"].size, 2)
    assert np.unique(ref, axis=0).shape[0] > 1
    # the slots' raster positions; a slot whose own pixel is among the
    # pixels that frames report points at it
    w = at["window_cols"]
    slot_flat = lay["slots/row"].astype(np.int64) * w + lay["slots/col"]
    pix_flat = lay["pixels/row"].astype(np.int64) * w + lay["pixels/col"]
    listed = lay["slots/pixel"] >= 0
    np.testing.assert_array_equal(pix_flat[lay["slots/pixel"][listed]], slot_flat[listed])
    assert np.isin(slot_flat[listed], pix_flat).all() and listed.mean() > 0.9
    raw = read_raster_samples(layout, (c0, c0 + n), mask_unlit=at["unlit_masked"])
    samples = raw[:, lay["slots/index"]]
    movie = _movie(tmp_path / "motion_correction" / MOVIE, at["num_channels"])
    assert movie.shape[1] == lay["frames/lines"].size
    # frames whose lines span an offset switch among them
    changed = np.flatnonzero(np.any(np.diff(ref, axis=0) != 0, axis=1))
    frames = np.unique(np.r_[0, 1, changed[:6], changed[:6] + 1, movie.shape[1] - 1])
    got = reference_frames(lay, samples, frames)
    want = movie[:, frames]
    assert np.array_equal(np.isnan(got), np.isnan(want))
    assert np.isfinite(want).mean() > 0.2
    np.testing.assert_allclose(got, want, rtol=2e-5, atol=1e-4, equal_nan=True)
    # without the offsets the frames are others: the samples are moved
    plain = dict(lay, attrs=dict(at, compensated=False))
    off = reference_frames(plain, samples, frames)
    both = np.isfinite(off) & np.isfinite(want)
    assert np.abs(off - want)[both].max() > 1.0


def test_version_3_files_are_read(patched: Registered, tmp_path: Path) -> None:
    """A file of version 3 is read with its slots' positions.

    Version 3 has no slot positions (registrations without online
    compensation); such a file gives the same frames.
    """
    layout, table, _root = patched
    export_layouts(table, tmp_path)
    out = tmp_path / "E1T1DMD1_F0LAYOUT.h5"
    new = read_layout(out)
    assert new["attrs"]["layout_version"] == 4
    assert not new["attrs"]["compensated"] and "lines/x" not in new
    np.testing.assert_array_equal(new["slots/row"], new["pixels/row"][new["slots/pixel"]])
    with h5py.File(out, "r+") as f:
        f.attrs["layout_version"] = 3
        del f["slots/row"], f["slots/col"]
    old = read_layout(out)
    assert old["attrs"]["layout_version"] == 3
    np.testing.assert_array_equal(old["slots/row"], new["slots/row"])
    np.testing.assert_array_equal(old["slots/col"], new["slots/col"])
    at = new["attrs"]
    raw = read_raster_samples(
        layout,
        (at["cycle0"], at["cycle0"] + at["n_cycles"]),
        mask_unlit=at["unlit_masked"],
    )
    samples = raw[:, new["slots/index"]]
    np.testing.assert_array_equal(
        reference_frames(old, samples, [3, 20]),
        reference_frames(new, samples, [3, 20]),
    )


def _shared_pulses(
    rate: np.ndarray,
    nxt: np.ndarray,
    rng: np.random.Generator,
    p_split: float = 0.35,
    k: float = 5.0,
    theta: float = 22.0,
) -> np.ndarray:
    """Compound-Poisson samples (slots, cycles) with pulses shared with the next slot.

    The pulses (gamma heights) are split with the next slot on the line with
    probability p_split, by a uniform fraction.

    Returns
    -------
    np.ndarray
        Rounded samples of shape (slots, cycles).
    """
    n_slots, n_cycles = rate.shape
    out = np.zeros((n_slots, n_cycles))
    counts = rng.poisson(rate)
    s, c = np.nonzero(counts)
    s, c = np.repeat(s, counts[s, c]), np.repeat(c, counts[s, c])
    height = rng.gamma(k, theta, s.size)
    split = (rng.random(s.size) < p_split) & (nxt[s] >= 0)
    frac = np.where(split, rng.random(s.size), 1.0)
    np.add.at(out, (s, c), height * frac)
    np.add.at(out, (nxt[s[split]], c[split]), height[split] * (1 - frac[split]))
    return np.round(out)


def test_pulse_statistics_recover_the_pulses() -> None:
    """Heights, split probability and split fractions of simulated shared pulses.

    Measured on the dim pairs only.
    """
    rng = np.random.default_rng(0)
    n_lines, per_line, n_cycles = 40, 30, 4000
    slot_line = np.repeat(np.arange(1, n_lines + 1), per_line)
    slot_pos = np.tile(np.arange(per_line), n_lines)
    nxt = next_slots(slot_line, slot_pos)
    # dim lines and bright lines; only the dim ones should be used
    level = np.where(slot_line <= 30, 0.01, 1.5)
    rate = np.repeat(level[:, None], n_cycles, 1)
    x = _shared_pulses(rate, nxt, rng)
    x[5, :50] = INVALID_SAMPLE
    samples = torch.from_numpy(x.astype(np.int16))[None]
    out = pulse_statistics(samples, nxt)
    single, split = out["height_single"][0], out["height_split"][0]
    assert out["pairs"][0] == 30 * (per_line - 2)
    n1, n2 = single.sum(), split.sum()
    assert n1 + n2 > 6_000
    # only the pulses of each pair's first slot are counted, and 0.35 of
    # them are split into the pair
    assert abs(n2 / (n1 + n2) - 0.35) < 0.02
    heights = np.arange(1, HEIGHT_BINS + 1)
    mean_height = ((single + split) * heights).sum() / (n1 + n2)
    assert abs(mean_height - 5.0 * 22.0) < 3.0
    frac = out["split_fraction"][0]
    assert frac.sum() == n2
    joint = out["split_joint"][0]
    assert joint.shape == (f0_layout.JOINT_BINS, SPLIT_BINS)
    assert np.array_equal(joint.sum(0), frac)
    width = HEIGHT_BINS // f0_layout.JOINT_BINS
    assert np.array_equal(joint.sum(1), split.reshape(-1, width).sum(1))
    assert np.abs(frac / n2 - 1 / SPLIT_BINS).max() < 0.02
    # isolated pair-cycles: both slots valid, their neighbours zero
    assert 0.9 < out["pair_cycles"][0] / (out["pairs"][0] * n_cycles) < 1.0
    stats = slot_statistics(samples)
    assert abs(stats["valid_share"][0, 5] - (1 - 50 / n_cycles)) < 1e-6
    assert abs(np.nanmean(stats["mean"][0, slot_line <= 30]) - 1.1) < 0.1


def test_pairs_next_to_unseen_samples_are_left_out() -> None:
    """A line with a sample that is not a raster slot.

    A pulse split with it would be counted truncated, so the pair before the
    gap is not used; a pair needs a slot before it, so none starts a run
    either.
    """
    rng = np.random.default_rng(2)
    # one line of eight samples; the one at position 4 is not a raster slot
    slot_line = np.ones(7, dtype=np.int64)
    slot_pos = np.array([0, 1, 2, 3, 5, 6, 7])
    nxt = next_slots(slot_line, slot_pos)
    assert list(nxt) == [1, 2, 3, -1, 5, 6, -1]
    x = (rng.random((7, 2000)) < 0.02) * 100
    samples = torch.from_numpy(x.astype(np.int16))[None]
    # without line ends, a slot without a next ends its run: pairs (1, 2),
    # (2, 3) and (5, 6); (0, 1) and (4, 5) start a run
    naive = pulse_statistics(samples, nxt)
    assert naive["pairs"][0] == 3
    out = pulse_statistics(samples, nxt, slot_pos == 7)
    # the sample after 3 is unseen: (2, 3) goes
    assert out["pairs"][0] == 2
    alone = (x[0] == 0) & (x[3] == 0)
    one = (x[1] > 0) & (x[2] == 0)
    both = (x[1] > 0) & (x[2] > 0)
    alone2 = x[4] == 0  # the pair (5, 6): slot 4 before it, nothing after it
    one2 = (x[5] > 0) & (x[6] == 0)
    both2 = (x[5] > 0) & (x[6] > 0)
    assert out["pair_cycles"][0] == alone.sum() + alone2.sum()
    assert out["height_single"][0].sum() == (one & alone).sum() + (one2 & alone2).sum()
    assert out["height_split"][0].sum() == (both & alone).sum() + (both2 & alone2).sum()


def test_run_starts_are_not_measured() -> None:
    """The sample before a run is not recorded but passes parts of its pulses on.

    Counted on the run's first slot they would look like small unsplit
    pulses.
    """
    rng = np.random.default_rng(6)
    n_cycles = 6000
    # the recorded run is the last six samples of a line of eight
    slot_line = np.ones(8, dtype=np.int64)
    slot_pos = np.arange(8)
    full = next_slots(slot_line, slot_pos)
    x = _shared_pulses(np.full((8, n_cycles), 0.01), full, rng, p_split=0.5)
    seen = x[2:]  # slots 0 and 1 are not recorded
    nxt = np.array([1, 2, 3, 4, 5, -1])
    out = pulse_statistics(torch.from_numpy(seen.astype(np.int16))[None], nxt)
    assert out["pairs"][0] == 4  # the pair starting the run is not used
    low = out["height_single"][0][:25].sum() / out["height_single"][0].sum()
    assert low < 0.02  # the simulated pulses are rarely below 25
    # the run's first slot alone: many small "pulses"
    first = seen[0][(seen[0] > 0) & (seen[1] == 0)]
    assert (first < 25).mean() > 5 * max(low, 0.01)


def test_layout_file_marks_line_ends(patched: Registered, tmp_path: Path) -> None:
    """slots/next links consecutive samples of neighbouring pixels.

    slots/line_end marks the slots that nothing follows which could share
    a pulse: a line's last sample, or one before a jump.
    """
    from giant_python.export.f0_layout import LAYOUT_VERSION, sharing_slots

    layout, table, _ = patched
    export_layouts(table, tmp_path)
    lay = read_layout(tmp_path / "E1T1DMD1_F0LAYOUT.h5")
    assert lay["attrs"]["layout_version"] == LAYOUT_VERSION
    idx = lay["slots/index"]
    consecutive = next_slots(layout.slot_line, layout.slot_pos)
    nxt, start, end = sharing_slots(layout)
    row = (layout.slot_pixel - 1) // layout.n_cols
    col = (layout.slot_pixel - 1) % layout.n_cols
    to = np.maximum(consecutive, 0)
    near = (np.abs(row[to] - row) <= 1) & (np.abs(col[to] - col) <= 1)
    assert np.array_equal(nxt >= 0, (consecutive >= 0) & near)
    assert np.array_equal(nxt[nxt >= 0], consecutive[nxt >= 0])
    last = layout.slot_pos == layout.n_per_channel[layout.slot_line - 1] - 1
    assert np.array_equal(end, last | ((consecutive >= 0) & ~near))
    # a slot starts a run when it starts its line or follows a jump
    follows_jump = np.zeros(nxt.size, bool)
    follows_jump[consecutive[(consecutive >= 0) & ~near]] = True
    assert np.array_equal(start, (layout.slot_pos == 0) | follows_jump)
    # the synthetic lines hold raster slots only: every slot is in the file
    assert np.array_equal(lay["slots/line_end"].astype(bool), end[idx])
    assert np.array_equal(lay["slots/next"] < 0, end[idx])


def test_pulses_are_not_measured_across_jumps() -> None:
    """A pair whose samples are not neighbouring pixels shares no pulse.

    It is not a pair; the slots on either side of the jump are measured as the
    ends of their runs.
    """
    rng = np.random.default_rng(4)
    n_cycles = 4000
    # one line of 8 samples: pixels 0-3 of a row, then a jump to 20-23
    slot_line = np.ones(8, dtype=np.int64)
    slot_pos = np.arange(8)
    cols = np.array([0, 1, 2, 3, 20, 21, 22, 23])

    class Layout:
        """One line of 8 samples: pixels 0-3 of a row, then a jump to 20-23."""

        n_cols = 50
        slot_pixel = 5 * 50 + cols + 1
        n_per_channel = np.array([8])

    Layout.slot_line, Layout.slot_pos = slot_line, slot_pos
    from giant_python.export.f0_layout import sharing_slots

    nxt, start, end = sharing_slots(Layout)
    assert list(nxt) == [1, 2, 3, -1, 5, 6, 7, -1]
    assert list(start) == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert list(end) == [False, False, False, True, False, False, False, True]
    # pulses split with probability 0.4 inside each run, none across the jump
    x = _shared_pulses(np.full((8, n_cycles), 0.01), nxt, rng, p_split=0.4)
    samples = torch.from_numpy(x.astype(np.int16))[None]
    out = pulse_statistics(samples, nxt, end)
    assert out["pairs"][0] == 4  # two per run: none starts a run
    n1, n2 = out["height_single"][0].sum(), out["height_split"][0].sum()
    assert abs(n2 / (n1 + n2) - 0.4) < 0.07
    # counting the jump as a pair adds a slot whose pulses are never split
    naive = pulse_statistics(samples, next_slots(slot_line, slot_pos))
    assert naive["pairs"][0] == 6
    m1, m2 = naive["height_single"][0].sum(), naive["height_split"][0].sum()
    assert m2 / (m1 + m2) < n2 / (n1 + n2)


def test_pulse_statistics_without_dim_pairs() -> None:
    """Bright pairs, in which pulses coincide, are never used.

    A recording without dim pairs gets empty histograms.
    """
    rng = np.random.default_rng(1)
    slot_line = np.repeat(np.arange(1, 21), 20)
    slot_pos = np.tile(np.arange(20), 20)
    nxt = next_slots(slot_line, slot_pos)
    # no sharing at all: any split pulse would be a coincidence
    x = _shared_pulses(np.full((400, 500), 0.8), nxt, rng, p_split=0.0)
    out = pulse_statistics(torch.from_numpy(x.astype(np.int16))[None], nxt)
    assert out["pairs"][0] == 0 and out["pair_cycles"][0] == 0
    for key in ("height_single", "height_split", "split_fraction"):
        assert out[key].sum() == 0
    # dim pairs without sharing: almost no pulse is counted as split
    x = _shared_pulses(np.full((400, 4000), 0.005), nxt, rng, p_split=0.0)
    out = pulse_statistics(torch.from_numpy(x.astype(np.int16))[None], nxt)
    n1, n2 = out["height_single"][0].sum(), out["height_split"][0].sum()
    assert out["pairs"][0] == 360 and n1 > 5000 and n2 / (n1 + n2) < 0.01
    rate = (n1 + n2) / out["pair_cycles"][0]
    assert abs(n2 / (n1 + n2) - rate) < 0.004  # the coincidences
    none = pulse_statistics(torch.zeros((1, 3, 10), dtype=torch.int16), np.full(3, -1))
    assert none["pairs"][0] == 0 and none["height_single"].sum() == 0


def _bursts(
    rate: np.ndarray,
    nxt: np.ndarray,
    rng: np.random.Generator,
    lengths: tuple[float, ...] = (0.5, 0.35, 0.12, 0.03),
) -> np.ndarray:
    """Draw samples (slots, cycles) of events that occupy 1-4 consecutive slots.

    The lengths have the given probabilities, every part 40 + 10 x its place
    in the burst (so that a part tells where in its burst it is).

    Returns
    -------
    np.ndarray
        Samples of shape (slots, cycles).
    """
    n_slots, n_cycles = rate.shape
    out = np.zeros((n_slots, n_cycles))
    counts = rng.poisson(rate)
    s, c = np.nonzero(counts)
    s, c = np.repeat(s, counts[s, c]), np.repeat(c, counts[s, c])
    length = rng.choice(4, s.size, p=lengths) + 1
    slot = s.copy()
    for k in range(4):
        on = (length > k) & (slot >= 0)
        np.add.at(out, (slot[on], c[on]), 40 + 10 * k)
        slot = np.where(slot >= 0, nxt[np.maximum(slot, 0)], -1)
    return out


def test_burst_cells() -> None:
    """The type of a burst.

    Its length, total and, for two samples, the smaller part's share.
    """
    from giant_python.export.f0_layout import N_CELLS, burst_cells

    assert N_CELLS == 162
    one = burst_cells(np.array([[35], [100], [405], [9000]]))
    assert one.tolist() == [3, 10, 40, 40]
    two = burst_cells(np.array([[10, 90], [90, 10], [50, 50], [300, 400]]))
    assert two.tolist() == [41 + 15, 41 + 15, 41 + 17, 41 + 30 * 3 + 2]
    assert burst_cells(np.array([[100, 100, 100]])).tolist() == [134 + 6]
    assert burst_cells(np.array([[250, 250, 250, 250]])).tolist() == [161]
    assert burst_cells(np.zeros((0, 2))).shape == (0,)


def test_burst_library_and_counts_by_stratum(patched: Registered, tmp_path: Path) -> None:
    """The library's counts are the events' length distribution.

    Its examples are whole events, part by part; the counts by stratum tell
    events whose rate follows brightness from events at a constant rate; the
    file holds both.
    """
    from giant_python.export.f0_layout import (
        BURST_EXAMPLES,
        N_CELLS,
        STRATA_EDGES,
        burst_cells,
        burst_statistics,
    )

    rng = np.random.default_rng(3)
    n_lines, per_line, n_cycles = 16, 40, 6000
    slot_line = np.repeat(np.arange(1, n_lines + 1), per_line)
    slot_pos = np.tile(np.arange(per_line), n_lines)
    nxt = next_slots(slot_line, slot_pos)
    # lines of four brightnesses (events per sample) and four bright lines
    levels = np.array([0.006, 0.016, 0.033, 0.066, 1.0])
    level = levels[np.minimum((slot_line - 1) // 3, 4)]
    x = _bursts(np.repeat(level[:, None], n_cycles, 1), nxt, rng)
    # events at one rate everywhere: one sample of 60
    extra = rng.random(x.shape) < 0.002
    x = x + 60 * extra
    x[7, :100] = INVALID_SAMPLE
    out = burst_statistics(torch.from_numpy(x.astype(np.int16))[None], nxt)
    counts = out["burst_counts"][0]
    assert counts[:4].sum() > 5000
    assert counts[4] < 0.01 * counts[:4].sum()
    for n in range(1, 5):
        kept = out["burst_examples"][0, n - 1]
        assert kept == min(BURST_EXAMPLES, counts[n - 1])
        parts = out[f"burst_{n}"][0, :kept]
        assert parts.shape[1] == n and (parts > 0).all()
        # almost all are one event: part k is 40 + 10 k, or the one of 60
        clean = (parts == 40 + 10 * np.arange(n)).all(1)
        if n == 1:
            clean |= parts[:, 0] == 60
        # (a long burst is more often two events that touch)
        assert clean.mean() > (0.9 if n < 3 else 0.7)
        assert (out[f"burst_{n}"][0, kept:] == 0).all()
        cells = out[f"burst_cell_{n}"][0, :kept]
        np.testing.assert_array_equal(cells, burst_cells(parts))
    # strata: the mean sample rises, the bright lines are not counted
    free, mean = out["strata_free"][0], out["strata_mean"][0]
    assert out["strata_edges"].tolist() == list(STRATA_EDGES)
    assert out["strata_bursts"].shape == (1, len(STRATA_EDGES) - 1, N_CELLS)
    used = free > 2e5
    assert used.sum() >= 4 and (np.diff(mean[used]) > 0).all()
    assert mean[used].max() < 8 and free.sum() <= 12 * 35 * n_cycles
    rate = out["strata_bursts"][0][used] / free[used][:, None]
    # one-sample events of 40 follow the mean; those of 60 do not
    photon = rate[:, 4] / mean[used]
    assert photon.max() < 1.2 * photon.min()
    np.testing.assert_allclose(rate[:, 6], 0.002, rtol=0.2)
    assert out["strata_longer"][0].sum() < 0.02 * out["strata_bursts"].sum()
    # nothing without dim chains
    bright = burst_statistics(
        torch.from_numpy(x[slot_line > 12].astype(np.int16))[None],
        next_slots(slot_line[slot_line > 12], slot_pos[slot_line > 12]),
    )
    assert bright["strata_free"].sum() == 0
    assert bright["burst_counts"].sum() == 0
    # the layout file carries the library and the tables
    _, table, _ = patched
    export_layouts(table, tmp_path)
    lay = read_layout(tmp_path / "E1T1DMD1_F0LAYOUT.h5")
    assert lay["photon/burst_counts"].shape == (2, 5)
    assert lay["photon/burst_3"].shape == (2, BURST_EXAMPLES, 3)
    assert lay["photon/burst_cell_2"].shape == (2, BURST_EXAMPLES)
    assert lay["photon/strata_bursts"].shape == (2, 8, N_CELLS)
    assert lay["photon/level_moments"].shape == (2, 18, 9)
    assert lay["photon/level_revisits"] in (0, 1)
    assert lay["attrs"]["burst_level"] == 2.0


def _level_case(
    rng: np.random.Generator, visits: int, n_cycles: int = 3000
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate a raster whose pixels are sampled visits times per cycle.

    It has lines of two brightnesses that change together from cycle to cycle;
    also returns the moments its events have per unit of mean.

    Returns
    -------
    x : np.ndarray
        Simulated samples of shape (slots, cycles).
    nxt : np.ndarray
        Index of the next slot on the line for each slot.
    pixel : np.ndarray
        Pixel index of each slot.
    slot_line : np.ndarray
        Line number of each slot.
    moments : np.ndarray
        The moments the events have per unit of mean.
    """
    per_line, n_pairs = 60, 24
    n_lines = n_pairs * visits
    slot_line = np.repeat(np.arange(1, n_lines + 1), per_line)
    slot_pos = np.tile(np.arange(per_line), n_lines)
    pair = (slot_line - 1) // visits
    pixel = pair * per_line + slot_pos
    nxt = next_slots(slot_line, slot_pos)
    rate = np.where(pair % 2 == 0, 0.05, 0.4)[:, None]
    if visits > 1:  # brightness that changes slowly: both visits see it
        wave = 1 + 0.6 * np.sin(np.arange(n_cycles) / 40.0)
        rate = rate * wave[None, :]
    else:
        rate = np.repeat(rate, n_cycles, 1)
    x = _bursts(rate, nxt, rng)
    lengths = np.array([0.5, 0.35, 0.12, 0.03])
    parts = 40.0 + 10 * np.arange(4)
    total = sum(lengths[n] * parts[: n + 1].sum() for n in range(4))
    want = np.zeros(9)
    for k in range(4):
        want[k] = sum(
            lengths[n] * (parts[: n + 1 - k] * parts[k : n + 1]).sum() for n in range(k, 4)
        )
    return x, nxt, pixel, slot_line, want / total


@pytest.mark.parametrize("visits", [2, 1])
def test_level_statistics_measure_the_events(visits: int) -> None:
    """The moments by level are those of the events, per unit of mean.

    At every brightness, also where the brightness changes between cycles (two
    visits per cycle) and for a raster without second visits.
    """
    from giant_python.export.f0_layout import LEVEL_EDGES, level_statistics

    rng = np.random.default_rng(5 + visits)
    x, nxt, pixel, line, want = _level_case(rng, visits)
    x[3, :50] = INVALID_SAMPLE
    out = level_statistics(torch.from_numpy(x.astype(np.int16))[None], nxt, pixel, line)
    assert out["level_revisits"] == (1 if visits > 1 else 0)
    assert out["level_edges"].tolist() == list(LEVEL_EDGES)
    n = out["level_samples"][0]
    full = np.flatnonzero(n > 2e5)
    assert full.size >= 2
    mean = out["level_mean"][0][full]
    assert mean.min() < 8 and mean.max() > 20
    per_mean = out["level_moments"][0][full] / mean[:, None]
    np.testing.assert_allclose(per_mean[:, 0], want[0], rtol=0.03)
    np.testing.assert_allclose(per_mean[:, 1], want[1], rtol=0.06)
    np.testing.assert_allclose(per_mean[:, 2], want[2], rtol=0.15)
    assert np.abs(per_mean[:, 4:]).max() < 0.03 * want[0]
    # zeros: no event covers the sample
    cover = 0.5 + 0.35 * 2 + 0.12 * 3 + 0.03 * 4
    total = 0.5 * 40 + 0.35 * 90 + 0.12 * 150 + 0.03 * 220
    dim = full[np.argmin(mean)]
    zero = np.exp(-out["level_mean"][0][dim] / total * cover)
    assert abs(out["level_zero"][0][dim] - zero) < 0.03
    if visits > 1:  # against the next cycle, the changing brightness counts
        naive = x.astype(np.float64).var(1).sum() / x.sum() * x.shape[1]
        assert naive > 1.15 * want[0]
    empty = level_statistics(
        torch.zeros((1, 4, 10), dtype=torch.int16),
        np.full(4, -1),
        np.arange(4),
        np.ones(4, dtype=np.int64),
    )
    assert empty["level_samples"].sum() == 0


def test_level_statistics_second_observation_is_on_a_later_line() -> None:
    """A line that samples its pixels twice in a row.

    The second sample of a pixel on the same line can share pulses with the
    first, so it is not taken as the second observation; the next line's is.
    """
    from giant_python.export.f0_layout import _second_visits, level_statistics

    rng = np.random.default_rng(13)
    n_lines, half, n_cycles = 48, 30, 3000
    slot_line = np.repeat(np.arange(1, n_lines + 1), 2 * half)
    slot_pos = np.tile(np.arange(2 * half), n_lines)
    pair = (slot_line - 1) // 2  # two lines sample the same pixels
    pixel = pair * half + slot_pos % half
    nxt = next_slots(slot_line, slot_pos)
    chain, other = _second_visits(nxt, pixel, slot_line)
    assert other is not None and chain[0].size > 1000
    assert (slot_line[other[0]] == slot_line[chain[0]] + 1).all()
    assert (pixel[other[0]] == pixel[chain[0]]).all()
    # the first of the later line's two samples, whichever copy asks
    assert (slot_pos[other[0]] == slot_pos[chain[0]] % half).all()
    # one line per pixel set: no second observation within the cycle
    _, none = _second_visits(nxt, slot_line * half + slot_pos % half, slot_line)
    assert none is None
    rate = np.where(pair % 2 == 0, 0.05, 0.4)[:, None]
    x = _bursts(np.repeat(rate, n_cycles, 1), nxt, rng)
    out = level_statistics(torch.from_numpy(x.astype(np.int16))[None], nxt, pixel, slot_line)
    lengths = np.array([0.5, 0.35, 0.12, 0.03])
    parts = 40.0 + 10 * np.arange(4)
    total = sum(lengths[n] * parts[: n + 1].sum() for n in range(4))
    var = sum(lengths[n] * (parts[: n + 1] ** 2).sum() for n in range(4))
    cov = sum(lengths[n] * (parts[:n] * parts[1 : n + 1]).sum() for n in range(1, 4))
    assert out["level_revisits"] == 1
    full = np.flatnonzero(out["level_samples"][0] > 2e5)
    per_mean = out["level_moments"][0][full] / out["level_mean"][0][full, None]
    np.testing.assert_allclose(per_mean[:, 0], var / total, rtol=0.03)
    np.testing.assert_allclose(per_mean[:, 1], cov / total, rtol=0.06)


def test_level_statistics_skip_the_visits_of_another_plane() -> None:
    """Lines of another plane between a pixel's two visits are no visits.

    Those lines sample the same pixels; marked by a negative pixel, they do not
    stand in as the next visit (which would leave no revisits and send the
    measurement to the next cycle).
    """
    from giant_python.export.f0_layout import _second_visits, level_statistics

    rng = np.random.default_rng(9)
    x, nxt, pixel, line, want = _level_case(rng, 3)
    # the middle line of each three is another plane: its slots link to
    # nothing, as sharing_slots restricted to the plane leaves them
    off = (line - 1) % 3 == 1
    nxt = np.where(off | off[np.maximum(nxt, 0)], -1, nxt)
    _, other = _second_visits(nxt, pixel, line)
    assert other is None  # the other plane's visit is taken and fails
    chain, other = _second_visits(nxt, np.where(off, -1, pixel), line)
    assert other is not None and chain[0].size > 1000
    assert not off[chain[0]].any() and not off[other[0]].any()
    assert (line[other[0]] - line[chain[0]] == 2).all()
    out = level_statistics(
        torch.from_numpy(x.astype(np.int16))[None],
        nxt,
        np.where(off, -1, pixel),
        line,
    )
    assert out["level_revisits"] == 1
    full = np.flatnonzero(out["level_samples"][0] > 2e5)
    per_mean = out["level_moments"][0][full] / out["level_mean"][0][full, None]
    np.testing.assert_allclose(per_mean[:, 0], want[0], rtol=0.03)
    np.testing.assert_allclose(per_mean[:, 1], want[1], rtol=0.06)

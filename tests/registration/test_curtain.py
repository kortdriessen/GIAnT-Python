"""Samples taken behind the DMD curtain (GIAnT-Python#66).

The synthetic recording's online offsets move the pattern by x in 1..3
columns; the curtain's last lit column is 41 at the raster's top row and 39
at its bottom row (the line shear), so the raster's right columns (up to 39)
move behind it at the larger offsets, and column 39 of rows 25-27 at all of
them.
"""

import dataclasses
import types
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster.trial_data import RasterPixelFrames
from giant_python.io.hdf5 import load_struct_h5
from giant_python.io.slap2_raster import (
    INVALID_SAMPLE,
    RasterLayout,
    _dmd_curtain,
    lit_mirrors,
    read_raster_samples,
    unlit_samples,
)
from giant_python.registration import multiroi
from giant_python.registration.frames import FrameFormer

from .synthetic import make_layout, online_offsets, write_recording

# the layout, its online offsets (x, y_header, y_dmd) and the tissue's motion
# as the pattern sees it
CurtainRecording = tuple[RasterLayout, tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]

N_ROWS = 36
CURTAIN = (0.05, 40.5 / 49 + 1 / 50)  # last lit column 40 at zero shear
SHEAR = np.linspace(1.5, -1.5, N_ROWS)
STRIP = (np.array([25, 26, 27]), 39)  # zero-based rows and column always unlit


@pytest.fixture(scope="module")
def curtain_recording(tmp_path_factory: pytest.TempPathFactory) -> CurtainRecording:
    """Layout and online offsets of a recording with a DMD curtain.

    Returns
    -------
    CurtainRecording
        The layout, the online offsets and the tissue's motion as the pattern sees it.
    """
    path = tmp_path_factory.mktemp("rec") / "curtain_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=900, seed=5, curtain=CURTAIN, shear=SHEAR)
    online = online_offsets(layout.total_lines)
    truth = write_recording(layout, seed=6, online=online)
    # the tissue's motion as the pattern sees it: the pattern follows the
    # online offsets
    seen = np.stack([truth[:, 0] - online[2], truth[:, 1] - online[0]], 1)
    return layout, online, seen


def plain(layout: RasterLayout) -> RasterLayout:
    """Return the same layout without a curtain.

    Returns
    -------
    RasterLayout
        A copy of layout with no DMD curtain and no line shear.
    """
    return dataclasses.replace(layout, dmd_curtain=None, line_shear=None)


def unlit_by_definition(
    layout: RasterLayout, online: tuple[np.ndarray, np.ndarray, np.ndarray], dmd_y: bool = True
) -> np.ndarray:
    """(slots, cycles): True where the slot's mirror is behind the curtain.

    The line's offsets (header x, DMD y; the header's y with dmd_y=False)
    put the slot's mirror there.

    Returns
    -------
    np.ndarray
        The (slots, cycles) bool array, True where the slot's mirror is behind the curtain.
    """
    x, y = online[0], online[2] if dmd_y else online[1]
    p = layout.lines_per_cycle
    lines = np.arange(layout.num_cycles)[None, :] * p + layout.slot_line[:, None]
    rows = (layout.slot_pixel - 1) // layout.n_cols
    cols = (layout.slot_pixel - 1) % layout.n_cols
    return ~lit_mirrors(layout, rows[:, None] + y[lines - 1], cols[:, None] + x[lines - 1])


def test_curtain_from_metadata() -> None:
    """The acquisition path's curtain and its DMD's line shear."""
    shear = np.arange(4.0)
    meta = types.SimpleNamespace(
        acquisitionPathName="Path2",
        machineConfiguration=[
            {
                "instanceName": "Path1",
                "configuration": {"dmdCurtain": [0.0, 1.0], "hDmd": "DMD1"},
            },
            {
                "instanceName": "Path2",
                "configuration": {
                    "dmdCurtain": np.array([[0.1], [0.9]]),
                    # slap2_utils gives some strings as character codes
                    "hDmd": np.array([68, 77, 68, 50], dtype=np.uint16),
                },
            },
            {"instanceName": "DMD2", "configuration": {"lineShear": shear}},
        ],
    )
    curtain, got = _dmd_curtain(meta, 4)
    np.testing.assert_array_equal(curtain, [0.1, 0.9])
    np.testing.assert_array_equal(got, shear)
    # a shear without one value per DMD row is taken as none
    np.testing.assert_array_equal(_dmd_curtain(meta, 5)[1], np.zeros(5))
    meta.acquisitionPathName = "Path3"
    assert _dmd_curtain(meta, 4) == (None, None)
    assert _dmd_curtain(types.SimpleNamespace(), 4) == (None, None)


def test_lit_mirrors_is_the_softwares_mask(curtain_recording: CurtainRecording) -> None:
    """The acquisition software's curtain mask (makeDmdCurtainMask).

    Written out mirror by mirror.
    """
    layout = curtain_recording[0]
    n = layout.n_cols
    want = np.zeros((layout.n_rows, n), dtype=bool)
    for r in range(layout.n_rows):
        for m in range(n):
            frac = m / (n - 1) - SHEAR[r] / n
            want[r, m] = CURTAIN[0] + 1 / n <= frac <= CURTAIN[1] - 1 / n
    got = lit_mirrors(layout, np.arange(layout.n_rows)[:, None], np.arange(n)[None, :])
    np.testing.assert_array_equal(got, want)
    last = n - 1 - np.argmax(got[:, ::-1], 1)
    assert last[8] == 41 and last[27] == 39


def test_unlit_samples_follow_the_offsets(curtain_recording: CurtainRecording) -> None:
    """Exactly the samples behind the curtain are found.

    They hold no light, and only they are marked invalid.
    """
    layout, online, _ = curtain_recording
    n_c = layout.num_cycles
    want = unlit_by_definition(layout, online)
    assert 0 < want.mean() < 0.1
    s, c = unlit_samples(layout, (0, n_c))
    got = np.zeros_like(want)
    got[s, c] = True
    np.testing.assert_array_equal(got, want)
    # the shear follows the y on the DMD, which switches 2-6 lines before
    # the header records it
    assert np.any(unlit_by_definition(layout, online, dmd_y=False) != want)
    raw = read_raster_samples(layout, (0, n_c))
    assert np.all(raw[:, want] == 0)
    masked = read_raster_samples(layout, (0, n_c), mask_unlit=True)
    assert np.all(masked[:, want] == INVALID_SAMPLE)
    np.testing.assert_array_equal(masked[:, ~want], raw[:, ~want])
    # a part of the recording and some of the slots
    cols = (layout.slot_pixel - 1) % layout.n_cols
    sl = np.flatnonzero(cols >= 36)
    part = read_raster_samples(layout, (100, 400), slots=sl, chunk_cycles=64, mask_unlit=True)
    np.testing.assert_array_equal(part, masked[:, sl, 100:400])
    # without a curtain in the metadata, the raw values
    np.testing.assert_array_equal(
        read_raster_samples(plain(layout), (0, n_c), mask_unlit=True), raw
    )
    assert unlit_samples(plain(layout), (0, n_c))[0].size == 0


def kernel_hits(
    layout: RasterLayout, unlit: np.ndarray, times: np.ndarray, reach: int, pixels: np.ndarray
) -> np.ndarray:
    """(frames, pixels): True where a frame's kernel holds an unlit sample.

    The kernel reaches reach lines to each side; True where it holds an
    unlit sample of the pixel.

    Returns
    -------
    np.ndarray
        The (frames, pixels) bool array, True where a frame's kernel holds an unlit sample.
    """
    p = layout.lines_per_cycle
    s, c = np.nonzero(unlit)
    lines = c * p + layout.slot_line[s]
    j = np.searchsorted(pixels, layout.slot_pixel[s])
    hit = np.zeros((times.size, pixels.size), dtype=bool)
    for f, t in enumerate(times):
        near = np.abs(lines - t) <= reach
        hit[f, j[near]] = True
    return hit


def test_frames_give_unlit_samples_no_weight(curtain_recording: CurtainRecording) -> None:
    """Pixels whose samples in a frame are all behind the curtain are NaN.

    Pixels with some are the mean of the lit ones, and every other value is
    unchanged bit for bit.
    """
    layout, online, _ = curtain_recording
    n_c = layout.num_cycles
    raw = read_raster_samples(layout, (0, n_c))
    masked = read_raster_samples(layout, (0, n_c), mask_unlit=True)
    times, dt = np.arange(30, layout.total_lines - 30, 97), 20
    former = FrameFormer(layout, masked, 0)
    v_mask = former.frames(times, dt)[0].numpy()
    v_raw = FrameFormer(layout, raw, 0).frames(times, dt)[0].numpy()
    reach = max(3 * dt, layout.lines_per_cycle)  # inclusive boundary
    hit = kernel_hits(
        layout,
        unlit_by_definition(layout, online),
        times,
        reach,
        former.pixels,
    )
    assert hit.any()
    np.testing.assert_array_equal(v_mask[:, ~hit], v_raw[:, ~hit])
    assert not np.isnan(v_raw).any()
    assert not np.isnan(v_mask[:, ~hit]).any()
    gone = np.isnan(v_mask[0])
    assert gone.any() and not gone[~hit].any()
    # the strip is missing in every frame
    strip = np.isin(former.pixels, STRIP[0] * layout.n_cols + STRIP[1] + 1)
    assert strip.sum() == STRIP[0].size and gone[:, strip].all()
    # where some samples are lit, the dark ones no longer pull values down
    some = hit & ~gone
    assert np.all(v_mask[:, some] >= v_raw[:, some])
    assert np.mean(v_mask[:, some] > v_raw[:, some]) > 0.5


def test_extraction_frames_give_unlit_samples_no_weight(
    curtain_recording: CurtainRecording,
) -> None:
    """SILo's raw frames (rawFramesAt) leave out the same samples."""
    layout, online, _ = curtain_recording
    ids = np.unique(layout.slot_pixel)
    times, dt = np.arange(40, layout.total_lines - 40, 89), 8
    got = RasterPixelFrames(layout, ids, times, dt, [0, 1]).frames(times)
    ref = RasterPixelFrames(plain(layout), ids, times, dt, [0, 1]).frames(times)
    values = got[0][:, :-1].numpy()  # (channels, pixels, frames)
    before = ref[0][:, :-1].numpy()
    # exclusive boundary: a kernel reaches max(3 dt, P) - 1 lines
    reach = max(3 * dt, layout.lines_per_cycle) - 1
    hit = kernel_hits(layout, unlit_by_definition(layout, online), times, reach, ids).T
    # equal to rounding: PixelFormer sums the weights of a band with an
    # invalid sample in another order than those of a band without one
    np.testing.assert_allclose(values[:, ~hit], before[:, ~hit], rtol=1e-14, atol=0)
    assert not np.isnan(values[:, ~hit]).any()
    strip = np.isin(ids, STRIP[0] * layout.n_cols + STRIP[1] + 1)
    assert np.isnan(values[:, strip]).all()
    assert not np.isnan(before).any()


def test_registration_window_ignores_the_curtain(curtain_recording: CurtainRecording) -> None:
    """The registration window is the bounding box of the first frame's pixels.

    Those are the pixels the first frame samples, lit or not: a column behind
    the curtain in that frame stays in the window.
    """
    from giant_python.registration.sources import _window_pixels

    layout, online, _ = curtain_recording
    x = online[0]
    dt = 2
    reach = max(3 * dt, layout.lines_per_cycle)
    # a frame whose kernel has x = 3 throughout: column 39 is unlit in
    # every row
    t = next(
        t
        for t in range(reach + 1, layout.total_lines - reach)
        if np.all(x[t - reach - 1 : t + reach] == 3)
    )
    n_c = layout.num_cycles
    masked = FrameFormer(layout, read_raster_samples(layout, (0, n_c), mask_unlit=True), 0)
    raw = FrameFormer(plain(layout), read_raster_samples(layout, (0, n_c)), 0)
    values = masked.frames([t], dt)[0].sum(0)[0].numpy()
    assert np.isnan(values[masked.cols == 39]).all()
    init = np.array([t, t + 500])
    np.testing.assert_array_equal(_window_pixels(masked, init, dt), _window_pixels(raw, init, dt))
    assert _window_pixels(masked, init, dt)[masked.cols == 39].any()


def test_registration_leaves_out_the_strip(
    curtain_recording: CurtainRecording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Registration forms its frames without the unlit samples.

    The strip is missing from the registered movie, and the motion follows the
    true motion (with the dark samples, which move with the offsets, it is off
    by 0.2-0.5 px rms in this recording).
    """
    layout, _, seen = curtain_recording
    params = multiroi.MultiRoiRegistrationParams(maxshift=6, compensate_online=False)
    out = {}
    for name, lay in (("curtain", layout), ("plain", plain(layout))):
        monkeypatch.setattr(multiroi, "raster_layout", lambda path, lay=lay: lay)
        res = multiroi.register_trial(
            layout.files[0],
            1,
            layout.total_lines - 200,
            tmp_path / f"{name}.tif",
            tmp_path / f"{name}.h5",
            params,
        )
        out[name] = (res, load_struct_h5(tmp_path / f"{name}.h5"))
    res, a = out["curtain"]
    dt = 1600 / 80  # the kernel that forms the frames
    kernel = np.exp(-np.abs(np.arange(-3 * dt, 3 * dt + 1)) / dt)
    kernel /= kernel.sum()
    for i, est in enumerate((res.motion_r, res.motion_c)):
        true = np.convolve(seen[:, i], kernel, "same")[res.ds_frames - 1]
        err = est - true
        assert np.sqrt(np.mean((err - np.median(err)) ** 2)) < 0.1
    # the registered movies ((frames, columns, rows) in the file): the strip
    # is missing in nearly every frame; registration moves the frames by up
    # to 2 px, so its neighbours are missing in part of them
    trim_r = a["slap2"]["trimRows"].ravel().astype(int)
    trim_c = a["slap2"]["trimCols"].ravel().astype(int)
    pad = int(params.maxshift)
    r = STRIP[0] + 1 - trim_r[0] + pad
    c = STRIP[1] + 1 - trim_c[0] + pad
    gone = {}
    for name in out:
        with h5py.File(tmp_path / f"{name}.tif", "r") as f:
            gone[name] = np.isnan(f["data"][:, c, r]).mean(0)
    assert np.all(gone["curtain"] > 0.9)
    assert gone["curtain"].mean() > gone["plain"].mean() + 0.05


def test_reg_stats_follow_the_alignment_file(
    curtain_recording: CurtainRecording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``giant reg-stats`` forms the frames as the registration did.

    Without the samples behind the curtain where the alignment file records
    slap2/unlitMasked, with them in files registered before.
    """
    from giant_python.pipeline.reg_stats import trial_stats
    from giant_python.registration.stats.io import read_stats, stats_path

    layout = curtain_recording[0]
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    movie = tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    last = layout.total_lines - 200
    params = multiroi.MultiRoiRegistrationParams(maxshift=6)
    multiroi.register_trial(layout.files[0], 1, last, movie, adata, params)
    from giant_python.registration.outputs import unlit_masked

    assert unlit_masked(adata)
    masks = []
    opened = multiroi.open_trial

    def spy(*args: object, **kwargs: object) -> object:
        """Record whether each open_trial call masks the unlit samples.

        Returns
        -------
        object
            What open_trial returns for the same arguments.
        """
        masks.append(args[5] if len(args) > 5 else kwargs["mask_unlit"])
        return opened(*args, **kwargs)

    monkeypatch.setattr(multiroi, "open_trial", spy)
    cmd = tmp_path / "cmd.h5"
    trial_stats(layout.files[0], 1, last, movie, adata, cmd, "cpu", {})
    a, b = read_stats(stats_path(movie)), read_stats(cmd)
    for k in a["gain"]:
        np.testing.assert_array_equal(a["gain"][k], b["gain"][k], err_msg=k)
    with h5py.File(adata, "r+") as f:  # as registered before the mask
        del f["slap2/unlitMasked"]
    assert not unlit_masked(adata)
    trial_stats(layout.files[0], 1, last, movie, adata, cmd, "cpu", {})
    assert masks == [True, False]

"""Reader, frame formation and registration on a synthetic recording."""

import dataclasses
import hashlib
import json
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import NoReturn
from unittest.mock import Mock, patch

import h5py
import numpy as np
import pytest
import torch
from numpy.typing import ArrayLike

from giant_python.io.hdf5 import load_struct_h5, save_struct_h5
from giant_python.io.slap2 import is_cycle_split
from giant_python.io.slap2_raster import (
    INVALID_SAMPLE,
    RasterLayout,
    read_line_offsets,
    read_raster_samples,
)
from giant_python.io.trial_table import read_trial_table
from giant_python.registration import frames as frames_module
from giant_python.registration import multiroi
from giant_python.registration.frames import FrameFormer

from .synthetic import HEADER_WORDS, make_layout, write_recording

Recording = tuple[RasterLayout, np.ndarray]
"""A synthetic recording's layout and its true motion."""


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> Recording:
    """Layout, data file and true motion of a 6-second recording.

    Returns
    -------
    Recording
        The recording's layout and its true motion.
    """
    path = tmp_path_factory.mktemp("rec") / "synthetic_DMD1-TRIAL000001.dat"
    layout = make_layout(path, n_cycles=1400)
    truth = write_recording(layout, invalid=0.002)
    return layout, truth


def frames_reference(
    layout: RasterLayout, samples: np.ndarray, times: np.ndarray, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel weighted means by the definition (slow loops).

    Returns
    -------
    num : np.ndarray
        Weighted sums of the valid samples, (channels, frames, pixels).
    den : np.ndarray
        The corresponding sums of the weights, same shape.
    """
    p, total = layout.lines_per_cycle, layout.total_lines
    pix = np.unique(layout.slot_pixel)
    dt_read = max(3 * dt, p)
    num = np.zeros((layout.num_channels, len(times), pix.size))
    den = np.zeros_like(num)
    for s in range(layout.slot_line.size):
        j = np.searchsorted(pix, layout.slot_pixel[s])
        for f, t in enumerate(times):
            lines = np.arange(max(1, t - dt_read), min(total, t + dt_read) + 1)
            lines = lines[(lines - 1) % p + 1 == layout.slot_line[s]]
            for ln in lines:
                w = np.exp(-abs(t - ln) / dt)
                for ch in range(layout.num_channels):
                    x = samples[ch, s, (ln - 1) // p]
                    if x != -32768:
                        num[ch, f, j] += w * x
                        den[ch, f, j] += w
    return num, den


def test_reader_and_line_headers(recording: Recording) -> None:
    """Samples land at their slots; header offsets decode."""
    layout, _ = recording
    s = read_raster_samples(layout, (10, 20), chunk_cycles=3)
    whole = read_raster_samples(layout, (0, layout.num_cycles))
    np.testing.assert_array_equal(s, whole[:, :, 10:20])
    p = layout.lines_per_cycle
    lines = np.array([1, p, p + 3, 5 * p + 2])
    x, y, z = read_line_offsets(layout, lines)
    cyc = (lines - 1) // p
    np.testing.assert_array_equal(x, cyc % 3)
    np.testing.assert_array_equal(y, -(cyc % 2))
    np.testing.assert_allclose(z, 0.25 * cyc)


def test_frame_former_matches_definition(recording: Recording) -> None:
    """Exp-kernel sums equal the definition, invalid samples masked."""
    layout, _ = recording
    samples = read_raster_samples(layout, (0, layout.num_cycles))
    times = np.array([1, 50, 333, 4000])
    former = FrameFormer(layout, samples, 0)
    num, den = former.sums(times, 20)
    want_num, want_den = frames_reference(layout, samples, times, 20)
    np.testing.assert_allclose(num.numpy(), want_num, rtol=1e-12)
    np.testing.assert_allclose(den.numpy(), want_den, rtol=1e-12)
    part = FrameFormer(layout, samples[:, :, 40:200], 40)
    np.testing.assert_allclose(part.sums([700], 20)[0].numpy(), former.sums([700], 20)[0].numpy())
    with pytest.raises(ValueError):
        part.sums([20], 20)


@pytest.fixture
def line_group_sums(
    recording: Recording, monkeypatch: pytest.MonkeyPatch
) -> Callable[[str], dict[str, list]]:
    """Run frame sums and record the batches for each grouping limit.

    Returns
    -------
    Callable
        ``run(device)``: for each limit (``"all"``, ``"default"``, ``"several"``,
        ``"singleton"``) the sums and the ``bmm`` batch shapes of the spread and the close
        frames.
    """
    layout, _ = recording
    samples = read_raster_samples(layout, (0, 100))
    layout = dataclasses.replace(layout, file_cycles=np.array([100]))
    spread = np.linspace(40, layout.total_lines - 40, 12).astype(int)
    close = np.arange(300, 300 + 16 * 20, 20)

    def run(device: str) -> dict[str, list]:
        """Use the CUDA limit or explicitly enable grouping on CPU.

        Returns
        -------
        dict
            Per limit, ``(sums, batch shapes)`` of the spread and the close frames.
        """
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("needs CUDA")
        former = FrameFormer(layout, samples, 0, device=device)
        if device == "cpu":
            original = former._line_sums

            def force_grouping(
                wt: torch.Tensor, samples: torch.Tensor, *, line_bytes: int | None
            ) -> tuple[torch.Tensor, torch.Tensor]:
                """Pass the test limit through the private override.

                Returns
                -------
                tuple of torch.Tensor
                    The line sums with the test limit.
                """
                return original(wt, samples, line_bytes=frames_module.LINE_BYTES)

            monkeypatch.setattr(former, "_line_sums", force_grouping)

        results = {}
        several = 3 * 8 * former._line_width * layout.num_cycles
        for case, limit in (
            ("all", 2**40),
            ("default", frames_module.LINE_BYTES),
            ("several", several),
            ("singleton", 1),
        ):
            monkeypatch.setattr(frames_module, "LINE_BYTES", limit)
            results[case] = []
            for times in (spread, close):
                with patch.object(torch, "bmm", wraps=torch.bmm) as bmm:
                    sums = former.sums(times, 20)
                batches = [tuple(call.args[0].shape) for call in bmm.call_args_list[::2]]
                results[case].append((sums, batches))
        return results

    return run


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_frame_sums_do_not_depend_on_the_line_groups(
    line_group_sums: Callable[[str], dict[str, list]], device: str
) -> None:
    """Sum lines in groups as all lines at once, to a relative 1e-12.

    The sums of lines taken in groups (the default bound, groups of several lines, one line per
    group) equal those of all lines at once to a relative 1e-12: the BLAS may order a product's
    additions differently for another number of lines in a batch (on a GPU about half of these
    sums differ in their last bit when 7 lines are taken as 2, 3 and 2). The frames are float32.
    On the CPU the frame former takes all lines at once
    (:func:`test_cpu_frame_sums_match_ungrouped_products`); here its grouping is forced. The
    batches are those the bounds ask for, on both devices.
    """
    results = line_group_sums(device)
    spread = [batches for _, batches in results["several"]][0]
    assert results["all"][0][1] == [(7, 12, 100)] * 2
    assert spread == [(2, 12, 100), (3, 12, 100), (2, 12, 100)] * 2
    for cases in results.values():
        for (sums, _), (reference, _) in zip(cases, results["all"]):
            torch.testing.assert_close(sums, reference, rtol=1e-12, atol=0)


def test_frame_bands_exercise_multiline_groups(
    line_group_sums: Callable[[str], dict[str, list]],
) -> None:
    """Check that spread frames span one band with several multiline groups."""
    results = line_group_sums("cpu")
    (_, spread), (_, close) = results["several"]
    for case in ("all", "default"):
        assert results[case][0][1] == [(7, 12, 100)] * 2
    assert spread == [(2, 12, 100), (3, 12, 100), (2, 12, 100)] * 2
    assert close == [(4, 16, 61), (3, 16, 61)] * 2
    assert results["singleton"][0][1] == [(1, 12, 100)] * 14


def test_line_groups_respect_the_byte_bound() -> None:
    """Fit whole lines under the cap and allow an oversized line by itself."""
    layout = make_layout(Path("unused"), n_cycles=2, p=5)
    samples = np.ones((2, layout.slot_line.size, 2), dtype=np.int16)
    former = FrameFormer(layout, samples, 0)
    weights = torch.ones((5, 1, 2), dtype=torch.float64)
    per_line = 8 * former._line_width * 2
    for limit, expected in ((5 * per_line // 2, [2, 1, 2]), (1, [1] * 5)):
        with patch.object(torch, "bmm", wraps=torch.bmm) as bmm:
            former._line_sums(weights, former._samples[0], line_bytes=limit)
        assert [call.args[0].shape[0] for call in bmm.call_args_list[::2]] == expected


def test_cpu_frame_sums_match_ungrouped_products(monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve the original CPU reduction exactly, even near cancellation."""
    layout = SimpleNamespace(
        lines_per_cycle=2,
        line_fast_z=np.array([1, 1]),
        slot_line=np.array([1, 2]),
        slot_pixel=np.array([1, 2]),
        total_lines=400,
        n_cols=2,
        num_channels=1,
    )
    distance = np.arange(1, 401) - 19
    signed = np.where(abs(distance) <= 18, distance, 0).astype(np.int16)
    samples = signed.reshape(200, 2).T[None]
    former = FrameFormer(layout, samples, 0)
    times, dt = np.array([19, 400]), 7
    monkeypatch.setattr(frames_module, "LINE_BYTES", 1)

    # One band over the full trial, using the original all-lines products.
    local, w, _, _ = former._tables(times, dt)
    weights = np.zeros((2, 2, 200))
    fi, li, ki = np.nonzero(w > 0)
    weights[fi, li, local[fi, li, ki]] = w[fi, li, ki]
    wt = torch.from_numpy(weights).permute(1, 0, 2)
    x = former._samples[0][former._line_slots]
    valid = x != INVALID_SAMPLE
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(64)
        reference = tuple(
            torch
            .bmm(wt, values.to(torch.float64).transpose(1, 2))
            .permute(1, 0, 2)
            .reshape(1, 2, -1)
            for values in (torch.where(valid, x, 0), valid)
        )
        torch.testing.assert_close(former.sums(times, dt), reference, rtol=0, atol=0)
    finally:
        torch.set_num_threads(threads)


def test_one_line_group_returns_products_without_copying(recording: Recording) -> None:
    """Reuse both product buffers when a one-frame reshape can be a view."""
    layout, _ = recording
    samples = read_raster_samples(layout, (0, 8))
    former = FrameFormer(layout, samples, 0)
    p, width = layout.lines_per_cycle, former._line_width
    weights = torch.ones((p, 1, 8), dtype=torch.float64)
    products = [torch.empty((p, 1, width), dtype=torch.float64) for _ in range(2)]
    with patch.object(torch, "bmm", side_effect=products):
        sums = former._line_sums(weights, former._samples[0], line_bytes=frames_module.LINE_BYTES)
    assert [s.data_ptr() for s in sums] == [part.data_ptr() for part in products]


def test_register_trial_recovers_motion(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovered motion follows the known motion (up to a constant)."""
    layout, truth = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=6, compensate_online=False)
    n_lines = 9000
    res = multiroi.register_trial(
        layout.files[0],
        1,
        n_lines,
        tmp_path / "m.tif",
        tmp_path / "a.h5",
        params,
    )
    dt = 1600 / 80
    kernel = np.exp(-np.abs(np.arange(-3 * dt, 3 * dt + 1)) / dt)
    kernel /= kernel.sum()
    true = np.stack([np.convolve(truth[:, i], kernel, "same")[res.ds_frames - 1] for i in (0, 1)])
    est = np.stack([res.motion_r, res.motion_c])
    err = est - true
    err -= np.median(err, axis=1, keepdims=True)
    assert np.sqrt(np.mean(err**2)) < 0.1
    a = load_struct_h5(tmp_path / "a.h5")
    assert a["slap2"]["varFacDS"].shape == (
        a["meanIM"].shape[1],
        a["meanIM"].shape[2],
        res.ds_frames.size,
    )
    np.testing.assert_array_equal(a["DSframes"].ravel(), res.ds_frames)
    assert not (tmp_path / "a.h5.partial").exists()


def digests(*paths: str | Path) -> list[str]:
    """SHA-256 of each file.

    Returns
    -------
    list[str]
        The hex digest of each of `paths`, in order.
    """
    return [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths]


@pytest.mark.parametrize("save_tif", [True, False])
def test_failed_rerun_keeps_the_previous_outputs(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, save_tif: bool
) -> None:
    """A run that fails while writing leaves an existing pair as it was."""
    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=5, save_tif=save_tif)
    movie = tmp_path / ("m.tif" if save_tif else "m.h5")
    adata = tmp_path / "a.h5"
    args = (layout.files[0], 1, 3000, movie, adata, params)
    multiroi.register_trial(*args)
    stats = movie.with_name(movie.stem + "_REGSTATS.h5")
    before = digests(movie, adata, stats)
    add = multiroi.OutputSink.add

    def fail_midway(
        self: multiroi.OutputSink,
        k: int,
        regs: list[torch.Tensor],
        var_factor: torch.Tensor,
        *rest: object,
    ) -> torch.Tensor:
        """Write 50 frames, then fail.

        Returns
        -------
        torch.Tensor
            The sum of the frame's registered channels, from the original add.

        Raises
        ------
        OSError
            At frame 50.
        """
        if k == 50:
            raise OSError("disk full")
        return add(self, k, regs, var_factor, *rest)

    def fail_at_the_end(*args: object, **kwargs: object) -> NoReturn:
        """Fail after the movie is complete.

        Raises
        ------
        OSError
            Always.
        """
        raise OSError("disk full")

    for target, name, fail in (
        (multiroi.OutputSink, "add", fail_midway),
        (multiroi, "alignment_fields", fail_at_the_end),
    ):
        with monkeypatch.context() as m:
            m.setattr(target, name, fail)
            with pytest.raises(OSError):
                multiroi.register_trial(*args)
        assert digests(movie, adata, stats) == before
        assert sorted(tmp_path.iterdir()) == sorted([movie, adata, stats])


def test_interrupted_publish_leaves_no_alignment_file(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pair that cannot be moved into place leaves no alignment file.

    The movie may then be new, but without an alignment file the trial is
    not taken for registered.
    """
    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=5, save_tif=False)
    movie, adata = tmp_path / "m.h5", tmp_path / "a.h5"
    args = (layout.files[0], 1, 3000, movie, adata, params)
    multiroi.register_trial(*args)
    replace = os.replace

    def refuse_alignment_file(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        """Fail to move the alignment file into place.

        Raises
        ------
        PermissionError
            If the destination is the alignment file.
        """
        if Path(dst) == adata:
            raise PermissionError("in use")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", refuse_alignment_file)
    with pytest.raises(PermissionError):
        multiroi.register_trial(*args)
    # the new movie and its statistics are in place, the alignment file not
    stats = movie.with_name(movie.stem + "_REGSTATS.h5")
    assert sorted(tmp_path.iterdir()) == sorted([movie, stats])


def blank_frames(
    monkeypatch: pytest.MonkeyPatch,
    blank: Callable[[np.ndarray], np.ndarray],
    half: Callable[[np.ndarray], np.ndarray] | None = None,
) -> None:
    """Frames formed at times where blank(times) holds have no samples.

    Where half(times) holds, the lower half of the raster has none.
    """
    from giant_python.registration.frames import FrameFormer

    frames = FrameFormer.frames

    def blanked(
        self: FrameFormer, times: ArrayLike, dt: int, channels: Sequence[int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Form the frames, with the selected ones emptied.

        Returns
        -------
        vals : torch.Tensor
            The frame values, NaN in the emptied frames (and in the lower half where
            half(times) holds).
        fresh : torch.Tensor
            The per-pixel freshness, zero where emptied.
        """
        vals, fresh = frames(self, times, dt, channels)
        t = np.asarray(times).ravel()
        lower = self.rows > np.median(self.rows)
        for i in np.flatnonzero(half(t) if half else []):
            vals[:, i, lower] = float("nan")
            fresh[i, lower] = 0
        hit = torch.as_tensor(blank(t), device=vals.device)
        vals[:, hit] = float("nan")
        fresh[hit] = 0
        return vals, fresh

    monkeypatch.setattr(FrameFormer, "frames", blanked)


@pytest.mark.parametrize("schedule", ["sequential", "grow"])
def test_frame_without_samples_is_missing(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule: str
) -> None:
    """A frame without valid samples in mid-trial gets NaN motion and an all-NaN movie frame.

    The other frames are registered exactly as in a run without that frame,
    and the trial does not fail.
    """
    from giant_python.registration.growth import MISSING

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=5, save_tif=False, schedule=schedule, compensate_online=False)
    dt = (1 / layout.line_period_s) / params.align_hz
    init, ds = multiroi.frame_times(1, 3000, dt, params.init_frames)
    k = 70
    assert ds[k] not in init
    times = multiroi.frame_times
    out = {}
    for name in ("blank", "without"):
        with monkeypatch.context() as m:
            if name == "blank":
                blank_frames(m, lambda t: t == ds[k])
            else:
                m.setattr(
                    multiroi,
                    "frame_times",
                    lambda *a: (times(*a)[0], np.delete(times(*a)[1], k)),
                )
            out[name] = multiroi.register_trial(
                layout.files[0],
                1,
                3000,
                tmp_path / f"{name}.h5",
                tmp_path / f"{name}_a.h5",
                params,
            )
    res, ref = out["blank"], out["without"]
    assert not res.registration_failed
    assert np.isnan([res.motion_r[k], res.motion_c[k], res.peak[k]]).all()
    others = np.arange(ds.size) != k
    for f in ("motion_r", "motion_c", "peak"):
        np.testing.assert_array_equal(getattr(res, f)[others], getattr(ref, f))
    n_ch = layout.num_channels
    with (
        h5py.File(tmp_path / "blank.h5") as a,
        h5py.File(tmp_path / "without.h5") as b,
    ):
        pages = a["data"][()]
        mine = np.s_[k * n_ch : (k + 1) * n_ch]
        assert np.isnan(pages[mine]).all()
        np.testing.assert_array_equal(np.delete(pages, mine, axis=0), b["data"][()])
    adata = load_struct_h5(tmp_path / "blank_a.h5")
    want = load_struct_h5(tmp_path / "without_a.h5")
    assert adata["registrationFailed"].item() == 0
    assert np.isnan(adata["motionDSr"].ravel()[k])
    assert np.isnan(adata["slap2"]["varFacDS"][..., k]).all()
    np.testing.assert_array_equal(adata["meanIM"], want["meanIM"])
    if schedule == "grow":
        assert adata["growthQC"]["kind"].ravel()[k] == MISSING


@pytest.mark.parametrize("schedule", ["sequential", "grow"])
def test_trial_without_samples_at_its_start_or_at_all(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, schedule: str
) -> None:
    """A recording that starts late is registered from its first frames with samples.

    It is registered in the usual window even if the first of them covers only
    part of the raster; a trial without any samples completes and is flagged.
    """
    from giant_python.registration.sources import make_source

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=5, save_tif=False, schedule=schedule, compensate_online=False)
    args = (layout.files[0], 1, 3000)
    lay, former, init, ds, dt = multiroi.open_trial(*args, params, torch.device("cpu"))
    window = make_source(lay, former, 1, 3000, init, ds, dt, False).window
    with monkeypatch.context() as m:
        # the first initial frames have no samples, the next one only half
        assert np.sum((init >= 1200) & (init < 1300)) == 1
        blank_frames(m, lambda t: t < 1200, lambda t: t < 1300)
        late = multiroi.register_trial(*args, tmp_path / "late.h5", tmp_path / "late_a.h5", params)
    early = late.ds_frames < 1200
    assert np.isnan(late.motion_r[early]).all()
    assert np.isfinite(late.motion_r[late.ds_frames >= 1200]).all()
    assert not late.registration_failed
    trim = load_struct_h5(tmp_path / "late_a.h5")["slap2"]
    np.testing.assert_array_equal(trim["trimRows"].ravel(), window.trim_rows)
    np.testing.assert_array_equal(trim["trimCols"].ravel(), window.trim_cols)
    with monkeypatch.context() as m:
        blank_frames(m, lambda t: np.ones(t.shape, dtype=bool))
        empty = multiroi.register_trial(
            *args, tmp_path / "empty.h5", tmp_path / "empty_a.h5", params
        )
    assert np.isnan(empty.motion_r).all() and empty.registration_failed
    with h5py.File(tmp_path / "empty.h5") as f:
        assert np.isnan(f["data"][()]).all()


def test_register_trial_keeps_fractional_lines(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fractional trial edges set the frame times, as in MATLAB.

    Trial tables of continuous recordings cut trials at linspace edges;
    MultiRoiRegistration uses them unrounded: ceil(first:dt:last).
    """
    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=6)
    first, last = 1000.4, 4000.7
    res = multiroi.register_trial(
        layout.files[0],
        first,
        last,
        tmp_path / "m.tif",
        tmp_path / "a.h5",
        params,
    )
    dt = 1600 / 80
    n = int(np.floor((last - first) / dt)) + 1
    np.testing.assert_array_equal(res.ds_frames, np.ceil(first + dt * np.arange(n)))
    assert res.ds_frames[0] == 1001


def test_register_multiroi_updates_trial_table(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline writes MATLAB-named outputs and motion_correction."""
    from giant_python.pipeline.register import register_multiroi

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    dat = Path(layout.files[0])
    name = dat.name
    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[name]], dtype=object),
            "epoch": np.array([[3.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": {
                "first_line": np.array([[1.0]]),
                "last_line": np.array([[3000.0]]),
            },
            "motion_correction": {"keep_me": 7.0},
        },
    )
    fields = register_multiroi(
        table,
        {"maxshift": 5, "save_tif": False},
        execution={"device": "cpu", "max_workers": 1},
    )
    assert fields["fn_adata"][0, 0] == "E3T1DMD1_ALIGNMENTDATA.h5"
    movie = tmp_path / "motion_correction" / fields["fn_reg_ds"][0, 0]
    assert movie.name == "E3T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5"
    with h5py.File(movie) as f:
        assert f["data"].shape[0] == 2 * 150
    tt = read_trial_table(table)
    mc = tt.motion_correction
    assert mc["keep_me"].item() == 7.0
    assert mc["fn_adata"] == "E3T1DMD1_ALIGNMENTDATA.h5"
    assert mc["align_params"]["alignHz"].item() == 80.0
    assert mc["registration_failed"].dtype == np.int8


def one_trial_table(layout: RasterLayout, tmp_path: Path) -> Path:
    """Write a MATLAB-style trial table with one 3000-line trial.

    Returns
    -------
    Path
        The trial table file.
    """
    dat = Path(layout.files[0])
    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[dat.name]], dtype=object),
            "epoch": np.array([[3.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": {
                "first_line": np.array([[1.0]]),
                "last_line": np.array([[3000.0]]),
            },
        },
    )
    return table


def test_rerun_keeps_the_saved_failure_flag(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reused outputs report the registrationFailed they were saved with."""
    from giant_python.pipeline.register import register_multiroi

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    table = one_trial_table(layout, tmp_path)
    run = {
        "params": {"maxshift": 5, "save_tif": False},
        "execution": {"device": "cpu", "max_workers": 1},
    }
    fields = register_multiroi(table, **run)
    assert not fields["registration_failed"][0, 0]
    adata = tmp_path / "motion_correction" / fields["fn_adata"][0, 0]
    with h5py.File(adata, "r+") as f:  # as if the motion had been too large
        f["registrationFailed"][...] = 1
    before = digests(adata)
    fields = register_multiroi(table, **run)
    assert digests(adata) == before  # reused, not registered again
    assert fields["registration_failed"][0, 0]
    assert read_trial_table(table).motion_correction["registration_failed"]


def test_rerun_with_other_settings_registers_again(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outputs are reused only if made with the requested settings."""
    from giant_python.pipeline.register import register_multiroi
    from giant_python.registration.outputs import SETTINGS_ATTR

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    table = one_trial_table(layout, tmp_path)
    execution = {"device": "cpu", "max_workers": 1}
    sequential = {"maxshift": 5, "save_tif": False}
    grow = dict(sequential, schedule="grow")
    fields = register_multiroi(table, sequential, execution=execution)
    adata = tmp_path / "motion_correction" / fields["fn_adata"][0, 0]
    first = digests(adata)
    assert "growthQC" not in load_struct_h5(adata)

    fields = register_multiroi(table, grow, execution=execution)
    assert digests(adata) != first  # registered again
    assert "growthQC" in load_struct_h5(adata)
    mc = read_trial_table(table).motion_correction
    assert mc["align_params"]["schedule"] == "grow"
    with h5py.File(adata) as f:
        saved = json.loads(f.attrs[SETTINGS_ATTR])
    assert saved["schedule"] == "grow" and saved["maxshift"] == 5
    assert "overwriteExisting" not in saved

    grown = digests(adata)
    register_multiroi(table, grow, execution=execution)
    assert digests(adata) == grown  # same settings: reused

    with h5py.File(adata, "r+") as f:  # outputs that do not record them
        del f.attrs[SETTINGS_ATTR]
    register_multiroi(table, grow, execution=execution)
    with h5py.File(adata) as f:
        assert SETTINGS_ATTR in f.attrs


def test_failed_rerun_does_not_name_the_old_outputs(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-registration that raises leaves the old files on disk but clears their names.

    So the table never pairs them with new settings.
    """
    from giant_python.pipeline.register import register_multiroi

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    table = one_trial_table(layout, tmp_path)
    execution = {"device": "cpu", "max_workers": 1}
    sequential = {"maxshift": 5, "save_tif": False}
    fields = register_multiroi(table, sequential, execution=execution)
    moco = tmp_path / "motion_correction"
    files = [moco / fields["fn_reg_ds"][0, 0], moco / fields["fn_adata"][0, 0]]
    before = digests(*files)

    def fail(*args: object, **kwargs: object) -> NoReturn:
        """Fail before anything is published.

        Raises
        ------
        OSError
            Always.
        """
        raise OSError("disk full")

    monkeypatch.setattr(multiroi, "register_trial", fail)
    fields = register_multiroi(table, dict(sequential, schedule="grow"), execution=execution)
    assert fields["fn_reg_ds"][0, 0] == fields["fn_adata"][0, 0] == ""
    assert fields["registration_failed"][0, 0]
    assert digests(*files) == before
    mc = read_trial_table(table).motion_correction
    assert mc["fn_reg_ds"] == mc["fn_adata"] == ""
    assert mc["registration_failed"]
    assert mc["align_params"]["schedule"] == "grow"


@pytest.mark.parametrize("case", ["row_major", "channels", "device"])
def test_rejected_request_writes_nothing(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """A request that fails validation leaves outputs and table untouched.

    Such requests are a row-major table, an unsupported recording, an
    unavailable device.
    """
    from giant_python.pipeline.register import register_multiroi

    layout, _ = recording
    lay = layout
    if case == "channels":
        lay = dataclasses.replace(layout, num_channels=3)
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: lay)
    table = one_trial_table(layout, tmp_path)
    if case == "row_major":
        with h5py.File(table, "r+") as f:
            f["row_major"][...] = 1
    moco = tmp_path / "motion_correction"
    moco.mkdir()
    old = [
        moco / "E3T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5",
        moco / "E3T1DMD1_ALIGNMENTDATA.h5",
    ]
    for p in old:
        p.write_bytes(b"from an earlier run")
    before = digests(table, *old)
    with pytest.raises(ValueError):
        register_multiroi(
            table,
            {"maxshift": 5, "save_tif": False, "overwrite_existing": True},
            execution={
                "device": "cuda:99" if case == "device" else "cpu",
                "max_workers": 1,
            },
        )
    assert digests(table, *old) == before
    assert sorted(moco.iterdir()) == sorted(old)


def test_ragged_table_skips_empty_cells(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cell without a recording (one path has fewer trials) is skipped and flagged.

    It gets empty output names; the other cells register.
    """
    from giant_python.pipeline.register import register_multiroi

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    dat = Path(layout.files[0])
    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[dat.name, dat.name], [dat.name, ""]], dtype=object),
            "epoch": np.array([[3.0, 3.0], [3.0, np.nan]]),
            "true_trial_ix": np.array([[1.0, 2.0]]),
            "slap2_info": {
                "first_line": np.array([[1.0, 3001.0], [1.0, np.nan]]),
                "last_line": np.array([[3000.0, 6000.0], [3000.0, np.nan]]),
            },
        },
    )
    fields = register_multiroi(
        table,
        {"maxshift": 5, "save_tif": False},
        execution={"device": "cpu", "max_workers": 1},
    )
    assert fields["fn_reg_ds"][1, 1] == fields["fn_adata"][1, 1] == ""
    np.testing.assert_array_equal(fields["registration_failed"], [[False, False], [False, True]])
    names = [
        fields[k][d, t] for k in ("fn_reg_ds", "fn_adata") for d, t in ((0, 0), (0, 1), (1, 0))
    ]
    assert all(names)
    moco = tmp_path / "motion_correction"
    stats = [
        n.replace("_REGISTERED_DOWNSAMPLED-", "_REGSTATS-") for n in names if "_REGISTERED_" in n
    ]
    assert sorted(p.name for p in moco.iterdir()) == sorted(names + stats)
    mc = read_trial_table(table).motion_correction
    assert mc["fn_reg_ds"][1, 1] == mc["fn_adata"][1, 1] == ""
    assert mc["registration_failed"][1, 1] == 1


def test_trial_table_update_keeps_other_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the registration fields are replaced, once all are written.

    Other entries of the group and their attributes are left untouched.
    """
    from giant_python.pipeline import register

    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": "d",
            "motion_correction": {
                "keep_me": 7.0,
                "fn_adata": "old.h5",
                "align_params": {"old_only": 1.0},
            },
        },
    )
    with h5py.File(table, "r+") as f:
        mc = f["motion_correction"]
        mc.attrs["note"] = "kept"
        mc["keep_me"].attrs["unit"] = "px"
        mc.create_dataset("empty", shape=(0, 0), dtype=np.float64)
        nested = mc.create_group("nested")
        nested.create_dataset("row_major", data=np.zeros((1, 1), np.uint8))
    fields = {
        "fn_adata": np.array([["new.h5"]], dtype=object),
        "registration_failed": np.array([[True]]),
        "align_params": {"alignHz": 80.0},
    }
    write = register.write_matlab_value

    def fail_on_align_params(grp: h5py.Group, key: str, value: dict | ArrayLike) -> None:
        """Fail while writing the last field.

        Raises
        ------
        OSError
            If key starts with align_params.
        """
        if key.startswith("align_params"):
            raise OSError("disk full")
        write(grp, key, value)

    def entries() -> set[str]:
        """Every entry under motion_correction.

        Returns
        -------
        set[str]
            The names of all groups and datasets under motion_correction in the table.
        """
        names = []
        with h5py.File(table) as f:
            f["motion_correction"].visit(names.append)
        return set(names)

    kept = {"keep_me", "empty", "nested", "nested/row_major"}
    with monkeypatch.context() as m:
        m.setattr(register, "write_matlab_value", fail_on_align_params)
        with pytest.raises(OSError):
            register._update_trial_table(table, fields)
    old = {"fn_adata", "align_params", "align_params/old_only"}
    assert entries() == kept | old
    assert load_struct_h5(table)["motion_correction"]["fn_adata"] == "old.h5"
    register._update_trial_table(table, fields)
    assert entries() == kept | {
        "fn_adata",
        "registration_failed",
        "align_params",
        "align_params/alignHz",
    }
    with h5py.File(table) as f:
        mc = f["motion_correction"]
        assert mc.attrs["note"] == "kept"
        assert mc["keep_me"].attrs["unit"] == "px"
        assert mc["empty"].shape == (0, 0)
    mc = load_struct_h5(table)["motion_correction"]
    assert mc["fn_adata"] == "new.h5"
    assert mc["registration_failed"].item() == 1
    assert mc["align_params"]["alignHz"].item() == 80.0


def test_register_multiroi_keeps_fractional_lines(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pipeline passes the table's fractional trial edges on unrounded."""
    from giant_python.io.hdf5 import load_struct_h5
    from giant_python.pipeline.register import register_multiroi

    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    dat = Path(layout.files[0])
    table = tmp_path / "trial_table.h5"
    first, last = 1000.4, 4000.7
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[dat.name]], dtype=object),
            "epoch": np.array([[3.0]]),
            "true_trial_ix": np.array([[1.0]]),
            "slap2_info": {
                "first_line": np.array([[first]]),
                "last_line": np.array([[last]]),
            },
        },
    )
    fields = register_multiroi(
        table,
        {"maxshift": 5, "save_tif": False},
        execution={"device": "cpu", "max_workers": 1},
    )
    adata = load_struct_h5(tmp_path / "motion_correction" / fields["fn_adata"][0, 0])
    adata = adata.get("aData", adata)
    dt = 1600 / 80
    n = int(np.floor((last - first) / dt)) + 1
    np.testing.assert_array_equal(np.ravel(adata["DSframes"]), np.ceil(first + dt * np.arange(n)))


def test_pipeline_reads_each_recording_once(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read a recording's layout once for all its trials.

    The trials of one recording share its layout, read once for the check before anything is
    written (reading it opens every file of a CYCLE-split recording), and are registered as with
    a layout read for every trial.
    """
    from giant_python.pipeline.register import register_multiroi

    layout, _ = recording
    reads = []
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: reads.append(path) or layout)
    dat = Path(layout.files[0])
    edges = [(1.0, 3000.0), (2500.5, 5500.25), (5000.0, 8000.0)]
    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[dat.name] * 3], dtype=object),
            "epoch": np.array([[1.0] * 3]),
            "true_trial_ix": np.array([[1.0, 2.0, 3.0]]),
            "slap2_info": {
                "first_line": np.array([[a for a, _ in edges]]),
                "last_line": np.array([[b for _, b in edges]]),
            },
        },
    )
    settings = {"maxshift": 5, "save_tif": False}
    fields = register_multiroi(table, settings, execution={"device": "cpu", "max_workers": 1})
    assert reads == [dat]
    assert not fields["registration_failed"].any()
    moco = tmp_path / "motion_correction"
    params = multiroi.MultiRoiRegistrationParams(**settings)
    for t, (first, last) in enumerate(edges):
        alone = [tmp_path / f"alone{t}.h5", tmp_path / f"alone{t}_a.h5"]
        multiroi.register_trial(dat, first, last, *alone, params)
        with h5py.File(moco / fields["fn_reg_ds"][0, t]) as a:
            with h5py.File(alone[0]) as b:
                np.testing.assert_array_equal(a["data"][()], b["data"][()])
        got = load_struct_h5(moco / fields["fn_adata"][0, t])
        ref = load_struct_h5(alone[1])
        for key in ("DSframes", "motionDSr", "motionDSc", "recNegErr"):
            np.testing.assert_array_equal(got[key], ref[key])
        np.testing.assert_array_equal(got["slap2"]["varFacDS"], ref["slap2"]["varFacDS"])
    assert len(reads) == 1 + len(edges)  # the trials alone read it each


def test_pipeline_reuses_only_shared_recording_layouts(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep only shared layouts and match standalone outputs on both paths."""
    from giant_python.pipeline import register

    shared, _ = recording
    dat = Path(shared.files[0])
    single_dat = tmp_path / "synthetic_DMD2-TRIAL000001.dat"
    single = make_layout(single_dat, n_cycles=500, seed=1, p=8)
    write_recording(single)
    layouts = {dat: shared, single_dat: single}
    reads = []

    def read_layout(path: Path) -> RasterLayout:
        """Record each layout read.

        Returns
        -------
        RasterLayout
            The layout of that file.
        """
        reads.append(path)
        return layouts[path]

    register_job = register._register_job

    def check_job_layout(job: dict) -> dict:
        """Check the dispatched layout before registering the trial.

        Returns
        -------
        dict
            The job's result.
        """
        assert job["layout"] is (shared if job["dat"] == dat else None)
        return register_job(job)

    monkeypatch.setattr(multiroi, "raster_layout", read_layout)
    monkeypatch.setattr(register, "_register_job", check_job_layout)
    first = np.array([[1.0, 2500.5], [1.0, np.nan]])
    last = np.array([[3000.0, 5500.25], [3000.0, np.nan]])
    table = tmp_path / "trial_table.h5"
    save_struct_h5(
        table,
        {
            "datadr": str(dat.parent),
            "savedr": str(tmp_path),
            "filename": np.array([[dat.name, dat.name], [str(single_dat), ""]], dtype=object),
            "epoch": np.ones((2, 2)),
            "true_trial_ix": np.array([[1.0, 2.0], [1.0, np.nan]]),
            "slap2_info": {"first_line": first, "last_line": last},
        },
    )
    settings = {"maxshift": 5, "save_tif": False}
    fields = register.register_multiroi(
        table,
        settings,
        execution={"device": "cpu", "max_workers": 1},
        stats=False,
    )
    assert reads == [dat, single_dat, single_dat]
    np.testing.assert_array_equal(fields["registration_failed"], [[False, False], [False, True]])
    moco = tmp_path / "motion_correction"
    params = multiroi.MultiRoiRegistrationParams(**settings)
    for d, t, path in ((0, 0, dat), (0, 1, dat), (1, 0, single_dat)):
        alone = [tmp_path / f"alone{d}{t}{suffix}.h5" for suffix in ("", "_a")]
        multiroi.register_trial(path, first[d, t], last[d, t], *alone, params, stats=False)
        assert digests(
            moco / fields["fn_reg_ds"][d, t], moco / fields["fn_adata"][d, t]
        ) == digests(*alone)


def test_a_job_registers_with_the_layout_it_carries(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Register a job with the layout it carries.

    A registration job takes the recording's layout with it, also through pickling (as to a
    worker process), and does not read it again; the outputs are those of a trial that reads
    its own layout.
    """
    import pickle

    from giant_python.pipeline import register

    layout, _ = recording
    params = multiroi.MultiRoiRegistrationParams(maxshift=5, save_tif=False)
    dat = Path(layout.files[0])
    job = {
        "dat": dat,
        "first": 1.0,
        "last": 3000.0,
        "movie": tmp_path / "job.h5",
        "adata": tmp_path / "job_a.h5",
        "params": params,
        "device": "cpu",
        "threads": None,
        "stats": False,
        "layout": layout,
    }

    def no_read(path: Path) -> NoReturn:
        """Fail: the layout must come with the job.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("the layout was read again")

    monkeypatch.setattr(multiroi, "raster_layout", no_read)
    res = register._register_job(pickle.loads(pickle.dumps(job)))
    assert res == {"failed": False, "error": None}
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    multiroi.register_trial(dat, 1.0, 3000.0, tmp_path / "own.h5", tmp_path / "own_a.h5", params)
    assert digests(job["movie"], job["adata"]) == digests(
        tmp_path / "own.h5", tmp_path / "own_a.h5"
    )
    # the check hands the layouts out by data file
    assert register._check_recordings([job, dict(job)]) == {dat: layout}


def test_unsupported_options_raise() -> None:
    """MATLAB options that are not ported are rejected."""
    with pytest.raises(NotImplementedError):
        multiroi.MultiRoiRegistrationParams(ref_stack_template=True)
    with pytest.raises(TypeError):
        from giant_python.models.params import resolve_registration_options

        resolve_registration_options({"compensateOnline": True})


def test_save_struct_h5_is_column_major(tmp_path: Path) -> None:
    """Values come back in MATLAB orientation and MATLAB classes."""
    path = tmp_path / "s.h5"
    save_struct_h5(
        path,
        {
            "a": np.arange(6.0).reshape(2, 3),
            "v": np.arange(4.0),
            "flag": True,
            "n": 3,
            "s": "text",
            "cells": np.array([["x"], ["yy"]], dtype=object),
            "g": {"single": np.float32(2.5)},
        },
    )
    with h5py.File(path) as f:
        assert f["a"].shape == (3, 2) and f["v"].shape == (4, 1)
        assert f["flag"].dtype == np.int8 and f["n"].dtype == np.float64
        assert f["row_major"][()] == 0
    back = load_struct_h5(path)
    np.testing.assert_array_equal(back["a"], np.arange(6.0).reshape(2, 3))
    assert back["v"].shape == (1, 4)
    assert back["s"] == "text"
    assert list(back["cells"].ravel()) == ["x", "yy"]
    assert back["g"]["single"].dtype == np.float32


def test_registration_runs_on_cuda_like_cpu(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CUDA and CPU give the same motion (skipped without a GPU)."""
    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=6)
    out = [
        multiroi.register_trial(
            layout.files[0],
            1,
            3000,
            tmp_path / f"{d}.tif",
            tmp_path / f"{d}.h5",
            params,
            device=d,
        )
        for d in ("cpu", "cuda")
    ]
    diff = np.hypot(out[0].motion_r - out[1].motion_r, out[0].motion_c - out[1].motion_c)
    # float32 sums differ in order; a near-tie peak may resolve differently
    assert np.median(diff) < 1e-3 and diff.max() < 0.1


def test_var_factor_deflate_keeps_values(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Deflated varFacDS (default) holds the same values as uncompressed."""
    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    for level in (0, 1):
        params = multiroi.MultiRoiRegistrationParams(
            maxshift=5, var_factor_deflate=level, save_tif=False
        )
        multiroi.register_trial(
            layout.files[0],
            1,
            3000,
            tmp_path / f"m{level}.h5",
            tmp_path / f"a{level}.h5",
            params,
        )
    with (
        h5py.File(tmp_path / "a0.h5") as a,
        h5py.File(tmp_path / "a1.h5") as b,
    ):
        assert a["slap2/varFacDS"].compression is None
        assert b["slap2/varFacDS"].compression == "gzip"
        np.testing.assert_array_equal(a["slap2/varFacDS"][()], b["slap2/varFacDS"][()])
    with h5py.File(tmp_path / "m1.h5") as m:
        assert m["data"].compression == "gzip"
        assert m["data"].compression_opts == 1


def test_cycle_split_names() -> None:
    """Files of CYCLE-split recordings are recognised by name only."""
    assert is_cycle_split("acq_DMD1-TRIAL000001-CYCLE-000000.dat")
    assert is_cycle_split("d/acq_DMD2-CYCLE-318000.dat")
    assert is_cycle_split("acq_DMD1-CYCLE000000.dat")
    assert not is_cycle_split("acq_DMD1-TRIAL000001.dat")
    assert not is_cycle_split("CYCLE-1/acq_DMD1-TRIAL000001.dat")


def split_recording(layout: RasterLayout, k: int, tmp_path: Path) -> RasterLayout:
    """Write the recording as two files, split before cycle k.

    Returns
    -------
    RasterLayout
        `layout` with its files replaced by the two split files.
    """
    raw = np.fromfile(layout.files[0], dtype=np.int16)
    head = raw[:HEADER_WORDS]
    body = raw[HEADER_WORDS:].reshape(layout.num_cycles, -1)
    files = []
    for name, part in (("a", body[:k]), ("b", body[k:])):
        path = tmp_path / f"split_{name}.dat"
        with open(path, "wb") as f:
            f.write(head.tobytes())
            f.write(part.tobytes())
        files.append(str(path))
    return dataclasses.replace(
        layout,
        files=tuple(files),
        file_cycles=np.array([k, layout.num_cycles - k]),
        file_offset_words=np.array([HEADER_WORDS, HEADER_WORDS]),
    )


def test_open_trial_checks_supplied_layout_files(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A supplied layout accepts later CYCLE parts and rejects other paths."""
    layout, _ = recording
    split = split_recording(layout, 200, tmp_path)
    monkeypatch.chdir(tmp_path)
    part = Path(split.files[1]).name
    args = (1, 3000, multiroi.MultiRoiRegistrationParams(), "cpu")
    with pytest.raises(ValueError, match="supplied layout"):
        multiroi.open_trial(Path("absent") / part, *args, layout=split)
    used, *_ = multiroi.open_trial(part, *args, layout=split)
    assert used is split


def test_split_recording_reads_and_registers_alike(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reads and registration across two files equal those of one file."""
    layout, _ = recording
    k = 500
    split = split_recording(layout, k, tmp_path)
    for cycles in ((k - 7, k + 9), (0, layout.num_cycles), (k + 3, k + 40)):
        np.testing.assert_array_equal(
            read_raster_samples(split, cycles, chunk_cycles=5),
            read_raster_samples(layout, cycles),
        )
    p = layout.lines_per_cycle
    lines = np.arange((k - 3) * p + 1, (k + 3) * p + 1)
    for a, b in zip(read_line_offsets(split, lines), read_line_offsets(layout, lines)):
        np.testing.assert_array_equal(a, b)
    params = multiroi.MultiRoiRegistrationParams(maxshift=5, save_tif=False)
    first, last = (k - 150) * p + 1, (k + 150) * p
    out = {}
    for name, lay in (("one", layout), ("two", split)):
        monkeypatch.setattr(multiroi, "raster_layout", lambda path, lay=lay: lay)
        out[name] = multiroi.register_trial(
            lay.files[0],
            first,
            last,
            tmp_path / f"m_{name}.h5",
            tmp_path / f"a_{name}.h5",
            params,
        )
    for f in ("ds_frames", "motion_r", "motion_c", "peak"):
        np.testing.assert_array_equal(getattr(out["one"], f), getattr(out["two"], f))


class _Collector:
    """Stands in for the output sink: keeps what the frame loop hands it."""

    def __init__(self) -> None:
        """Nothing collected yet."""
        self.frames = {}

    def add(
        self,
        k: int,
        regs: torch.Tensor | Sequence[torch.Tensor],
        var_factor: torch.Tensor,
        motion: tuple[float, float] | None = None,
    ) -> torch.Tensor:
        """Keep frame ``k``.

        Returns
        -------
        torch.Tensor
            The sum of its channels.
        """
        regs = torch.stack(list(regs)) if not torch.is_tensor(regs) else regs
        self.frames[k] = (regs.clone(), var_factor.clone(), motion)
        return regs.sum(0) if regs.shape[0] > 1 else regs[0]

    def add_missing(self, k: int) -> None:
        """Keep a missing frame."""
        self.frames[k] = None


def _loop_step_by_step(
    source: multiroi.PlainFrames | multiroi.CompensatedFrames,
    state: multiroi.TemplateState,
    ds: np.ndarray,
    params: multiroi.MultiRoiRegistrationParams,
    sink: _Collector,
    chunk: int = 32,
) -> np.ndarray:
    """Run the sequential schedule one step at a time.

    As it was before its device calls were gathered: the whole matching template cropped,
    ``match_maps`` on the frame's device, every channel resampled alone.

    Returns
    -------
    np.ndarray
        ``(3, frames)``: each frame's motion (rows, columns) and peak.
    """
    from giant_python.registration.interpolation import interp_frame
    from giant_python.registration.matching import match_maps
    from giant_python.registration.outputs import matlab_round
    from giant_python.registration.sources import has_samples

    m = int(params.maxshift)
    window = source.window
    h, w = window.shape
    motion = np.zeros((3, ds.size))
    init_r = init_c = 0
    prev = (0.0, 0.0)
    for a in range(0, ds.size, chunk):
        vals, fresh = source.frames(ds[a : a + chunk])
        present = has_samples(vals)
        mov = torch.sqrt(vals.sum(0))
        for i in range(vals.shape[1]):
            if not present[i]:
                motion[:, a + i] = np.nan
                sink.add_missing(a + i)
                continue
            tmpl = state.matching_template()[
                m - init_r : m - init_r + h, m - init_c : m - init_c + w
            ]
            search = max(abs(init_c), abs(init_r), params.clip_shift)
            mot, pk, _ = match_maps(
                mov[i : i + 1], fresh[i : i + 1], tmpl,
                window.rows, window.cols, search,
            )  # fmt: skip
            if torch.isnan(pk[0]):
                mr, mc = prev
            else:
                mr, mc = init_r + float(mot[0, 0]), init_c + float(mot[0, 1])
            motion[:, a + i] = mr, mc, float(pk[0])
            prev = (mr, mc)
            fimg = window.image(fresh[i], 0.0)
            regs = [
                interp_frame(window.image(vals[ch, i], float("nan")), fimg, mr, mc, m)
                for ch in range(vals.shape[0])
            ]
            total = sink.add(a + i, [r for r, _ in regs], regs[0][1], (mr, mc))
            state.add(regs[0][0] + regs[1][0] if len(regs) > 1 else total)
            init_r = int(np.clip(matlab_round(mr), -m, m))
            init_c = int(np.clip(matlab_round(mc), -m, m))
    return motion


@pytest.mark.parametrize("clip_shift", [5, 1])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_frame_loop_equals_the_loop_step_by_step(
    recording: Recording, monkeypatch: pytest.MonkeyPatch, clip_shift: int, device: str
) -> None:
    """Gather the frame loop's device calls without changing a bit.

    The frame loop gathers its device calls (the template's part, the shifted positions formed
    once, the peak found in memory, the channels resampled together): every frame's motion,
    peak, registered channels and variance factor are, bit for bit, those of the loop written
    one step at a time. With ``clip_shift=1`` some frames are searched wider than usual (the
    positions are then formed for the frame), and some frames are missing.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=6, clip_shift=clip_shift)
    got = {}
    lay, former, init, ds, dtk = multiroi.open_trial(layout.files[0], 1.0, 9000.0, params, device)
    gone = ds[[70, 71, 120]]  # frames without samples
    blank_frames(monkeypatch, lambda t: np.isin(t, gone))
    for name in ("gathered", "stepwise"):
        source = multiroi.make_source(lay, former, 1.0, 9000.0, init, ds, dtk, False)
        state, _ = multiroi.build_template(source, init, params, torch.float32)
        sink = _Collector()
        if name == "gathered":
            motion = np.stack(
                multiroi.register_sequential(source, state, ds, params, sink, torch.float32)
            )
        else:
            motion = _loop_step_by_step(source, state, ds, params, sink)
        got[name] = (motion, sink.frames, state.template.clone())
    (mot_a, frames_a, tmpl_a), (mot_b, frames_b, tmpl_b) = got.values()
    np.testing.assert_array_equal(mot_a, mot_b)
    np.testing.assert_array_equal(tmpl_a.cpu().numpy(), tmpl_b.cpu().numpy())
    assert frames_a.keys() == frames_b.keys() and len(frames_a) == mot_a.shape[1]
    missing = [k for k, v in frames_a.items() if v is None]
    assert missing == [k for k, v in frames_b.items() if v is None]
    assert missing == [70, 71, 120]
    assert np.isnan(mot_a[0, missing]).all()
    searched_wider = np.nanmax(np.abs(np.round(mot_a[:2]))) > clip_shift
    assert searched_wider == (clip_shift == 1)
    for k, a in frames_a.items():
        if a is None:
            continue
        b = frames_b[k]
        np.testing.assert_array_equal(a[0].cpu().numpy(), b[0].cpu().numpy())
        np.testing.assert_array_equal(a[1].cpu().numpy(), b[1].cpu().numpy())
        assert a[2] == b[2]


def test_all_missing_frames_do_not_build_shift_index(monkeypatch: pytest.MonkeyPatch) -> None:
    """Write missing outputs without building an unused shift index."""
    coord = torch.tensor([0])
    source = SimpleNamespace(
        window=SimpleNamespace(shape=(1, 1), rows=coord, cols=coord),
        frames=Mock(
            return_value=(
                torch.full((1, 2, 1), float("nan")),
                torch.zeros(2, 1),
            )
        ),
    )
    index = Mock(wraps=multiroi.shift_index)
    monkeypatch.setattr(multiroi, "shift_index", index)
    sink = _Collector()
    params = multiroi.MultiRoiRegistrationParams(clip_shift=100)
    motion = multiroi.register_sequential(source, None, np.arange(2), params, sink, torch.float32)
    index.assert_not_called()
    assert sink.frames == {0: None, 1: None}
    assert np.isnan(motion).all()


def test_cuda_output_sink_writes_resampled_pages(tmp_path: Path) -> None:
    """CUDA movie and variance pages agree with per-channel resampling."""
    from giant_python.registration.interpolation import interp_frame

    if not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    channels = torch.arange(24, dtype=torch.float32, device="cuda").reshape(2, 3, 4)
    freshness = torch.full_like(channels[0], 0.5)
    args = (freshness, 0.25, -0.5, 1)
    regs, variance = interp_frame(channels, *args)
    stepwise = [interp_frame(channel, *args) for channel in channels]

    movie, adata = tmp_path / "movie.h5", tmp_path / "alignment.h5"
    sink = multiroi.OutputSink(
        movie, adata, variance.shape, 1, len(channels), False, channels.device
    )
    sink.add(0, regs, variance)
    sink.finish({})
    with h5py.File(movie) as f:
        np.testing.assert_array_equal(
            f["data"][()],
            np.stack([reg.cpu().numpy().T for reg, _ in stepwise]),
        )
    with h5py.File(adata) as f:
        np.testing.assert_array_equal(f["slap2/varFacDS"][0], stepwise[0][1].cpu().numpy().T)


def test_held_downsampled_frames_do_not_change_the_outputs(
    recording: Recording, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Copy the downsampled frames in groups without changing the outputs.

    The downsampled frames behind recNegErr are copied from the device in groups; the group's
    size does not change a byte of the outputs.
    """
    layout, _ = recording
    monkeypatch.setattr(multiroi, "raster_layout", lambda path: layout)
    params = multiroi.MultiRoiRegistrationParams(maxshift=5, save_tif=False)
    made = []
    for held in (1, 7, 32, 10**6):
        monkeypatch.setattr(multiroi, "DS_HELD", held)
        paths = (tmp_path / f"m{held}.h5", tmp_path / f"a{held}.h5")
        multiroi.register_trial(layout.files[0], 1, 3000, *paths, params)
        made.append(digests(*paths))
    assert all(d == made[0] for d in made)
    rec = load_struct_h5(tmp_path / "a7.h5")["recNegErr"]
    assert np.isfinite(rec).all() and rec.size == 150

"""Tests of SILo's summaries in GIAnT-MATLAB's schema.

The summaries are saveExperimentSummaryH5, savePerTrialSummaryH5.
"""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import numpy.typing as npt
import pytest

from giant_python.extraction.raster.alignment import TrialWarp
from giant_python.extraction.raster.kinetics import KineticsTest
from giant_python.extraction.raster.plan import (
    ExtractionPlan,
    PlanParams,
    group_sources,
)
from giant_python.extraction.raster.results import TrialOutcome, TrialRecord
from giant_python.extraction.raster.solver import TrialActivity
from giant_python.extraction.raster.summary import (
    AlignmentRecord,
    PathResult,
    _nearest,
    kinetics_test,
    write_summaries,
)
from giant_python.io.hdf5 import load_struct_h5
from giant_python.models.params import SiloParams

H, W, C = 14, 18, 2
N_TRIALS = 3
FRAMES = {1: 30, 2: 40}  # trial 0 is not valid
SHIFTS = np.array([[np.nan, np.nan], [0.0, 0.0], [1.0, -2.0]])


def make_plan() -> ExtractionPlan:
    """Build a plan of four sources on a 14 x 18 frame, three trials.

    Returns
    -------
    ExtractionPlan
        The plan.
    """
    rng = np.random.default_rng(0)
    rows, cols = np.array([3, 4, 9, 10]), np.array([3, 5, 12, 15])
    sel = np.zeros((H, W), bool)
    for r, c in zip(rows, cols):
        sel[max(r - 2, 0) : r + 3, max(c - 2, 0) : c + 3] = True
    groups = group_sources(rows, cols, sel, 3, 6)
    mean_aligned = rng.random((N_TRIALS, H, W, C)) + 1
    act_aligned = rng.random((N_TRIALS, H, W))
    act_aligned[0] = np.nan
    mean_aligned[0] = np.nan
    sel_cols, sel_rows = np.nonzero(sel.T)
    lists = []
    for r, c in zip(rows, cols):
        near = (abs(sel_rows - r) <= 2) & (abs(sel_cols - c) <= 2)
        lists.append(np.flatnonzero(near))
    return ExtractionPlan(
        params=PlanParams(),
        keep_trials=np.ones(N_TRIALS, bool),
        template=np.zeros((H + 10, W + 10)),
        template_trials=np.arange(N_TRIALS),
        shifts=SHIFTS,
        corr=np.array([np.nan, 0.9, 0.95]),
        corr_thresh=0.5,
        act_valid_pix=np.ones(N_TRIALS),
        valid_trials=np.array([1, 2]),
        warp=TrialWarp.from_shifts(SHIFTS),
        mean_ims=mean_aligned.copy(),
        act_ims=act_aligned.copy(),
        mean_aligned=mean_aligned,
        act_aligned=act_aligned,
        mean_im=np.nanmean(mean_aligned[1:], axis=0),
        act_im=rng.random((H, W)),
        soma_mask=np.zeros((H, W), bool),
        px_always_valid=np.ones((H, W), bool),
        seeds=np.zeros((4, 4)),
        source_rows=rows,
        source_cols=cols,
        source_values=np.ones(4),
        sel=sel,
        source_pixels=lists,
        groups=groups,
        trial_peaks=[None, None, None],
        trial_discard=[None, None, None],
    )


def outcome(t: int, n_px: int, extracted: bool = True) -> TrialOutcome:
    """Build a trial's outcome with distinct values per source and channel.

    Returns
    -------
    TrialOutcome
        The outcome; without activity when extracted is False.
    """
    n = FRAMES[t]
    rng = np.random.default_rng(t)
    rec = TrialRecord(
        frame_lines=100 * t + np.arange(n) * 8 + 1,
        discard=np.arange(n) % 7 == 0,
        global_f=rng.random((C, n)),
        roi_f=rng.random((2, C, n)),
        roi_fsvd=rng.random((2, C, n)),
    )
    if not extracted:
        return TrialOutcome(rec)
    fp = rng.random((n_px, 4)).astype(np.float32)
    fp[0, 1] = np.nan  # a pixel outside source 1's subproblem
    base = np.arange(4)[None, :, None] * 10 + np.arange(C)[:, None, None]
    trace = base + rng.random((C, 4, n))
    act = TrialActivity(
        footprints=fp,
        events=trace + 0.1,
        denoised=trace + 0.2,
        ls=trace,
        f0=trace + 0.3,
        snr=np.array([1.0, 2.0, np.nan, 4.0]) * t,
    )
    return TrialOutcome(rec, act)


def alignment(t: int) -> AlignmentRecord:
    """Build a registration record with 5 registered frames over the trial.

    Returns
    -------
    AlignmentRecord
        The record.
    """
    ds = np.linspace(100 * t + 1, 100 * t + 1 + FRAMES[t] * 8, 5)
    return AlignmentRecord(
        ds_frames=ds,
        motion_r=np.linspace(0, 1, 5),
        motion_c=np.linspace(1, 0, 5),
        online_x=np.arange(5.0),
        online_y=-np.arange(5.0),
        online_z=np.zeros(5),
        z_depth=-18.75,
    )


@pytest.fixture
def written(tmp_path: Path) -> tuple[Path, Path, PathResult]:
    """Write both summaries of one path (activity channel 2).

    Returns
    -------
    tuple of (Path, Path, PathResult)
        The experiment summary's file, the per-trial summary's file and the path's result.
    """
    plan = make_plan()
    n_px = plan.n_pixels
    result = PathResult(
        plan=plan,
        trials=[None, outcome(1, n_px), lambda: outcome(2, n_px)],
        alignment=[None, alignment(1), alignment(2)],
        roi_labels=["spine01", "soma"],
        roi_masks=[np.eye(H, W, dtype=bool), np.ones((H, W), bool)],
        z_depth=-18.75,
        trial_peaks=[
            np.array([[1.0, 2.0, 3.0, 0.5]]),
            None,
            np.array([[1.0, 5.0, 6.0, 0.5], [2.0, 7.0, 8.0, 0.4]]),
        ],
    )
    result.kinetics = KineticsTest(
        keep=np.array([True, False, True, True]),
        score=np.array([0.9, 0.1, np.nan, 0.5]),
        n_events=np.array([10, 7, 2, 6]),
    )
    params = SiloParams(
        activity_channel=2,
        footprint_variance="model",
        seed_fit="matlab",
        seed_merge_px=0.0,
        f0_im_trim_s=None,
    ).to_matlab(C, 80.0, 4, "a", "b")
    exp, per = tmp_path / "experiment_summary.h5", tmp_path / "per.h5"
    write_summaries(exp, per, [result, None], params, N_TRIALS, C, 2)
    return exp, per, result


def sizes(path: Path) -> dict[str, tuple]:
    """Return every dataset's MATLAB size and class.

    Returns
    -------
    dict of str to tuple
        For each dataset's name, its MATLAB size, dtype kind and item size.
    """
    out = {}
    with h5py.File(path, "r") as f:

        def visit(name: str, obj: object) -> None:
            """Record a dataset."""
            if isinstance(obj, h5py.Dataset):
                out[name] = (
                    obj.shape[::-1],
                    obj.dtype.kind,
                    obj.dtype.itemsize,
                )

        f.visititems(visit)
    return out


def test_experiment_summary_schema(written: tuple[Path, Path, PathResult]) -> None:
    """Names, MATLAB sizes and classes of saveExperimentSummaryH5."""
    exp, _, _ = written
    s = sizes(exp)
    total = sum(FRAMES.values())
    want = {
        "Path1/Z_depths": ((1, 1), "f", 8),
        "Path1/frame_info/trial_num_frames": ((N_TRIALS, 1), "i", 4),
        "Path1/frame_info/offlineXshifts": ((total, 1), "f", 8),
        "Path1/frame_info/offlineYshifts": ((total, 1), "f", 8),
        "Path1/frame_info/frame_line_idxs": ((total, 1), "i", 4),
        "Path1/frame_info/discard_frames": ((total, 1), "i", 1),
        "Path1/frame_info/onlineXshifts": ((total, 1), "f", 8),
        "Path1/frame_info/onlineYshifts": ((total, 1), "f", 8),
        "Path1/frame_info/onlineZshifts": ((total, 1), "f", 8),
        "Path1/frame_info/trial_alignment_affine": ((N_TRIALS, 2, 3), "f", 8),
        "Path1/visualizations/mean_im": ((C, 1, H, W), "f", 8),
        "Path1/visualizations/act_im": ((1, H, W), "f", 8),
        "Path1/visualizations/act_im_peaks": ((3, 3), "f", 8),
        "Path1/global/F": ((C, total), "f", 8),
        "Path1/user_rois/labels": ((2, 1), "O", 8),
        "Path1/user_rois/mask": ((2, 1, H, W), "u", 1),
        "Path1/user_rois/F": ((2, C, total), "f", 8),
        "Path1/user_rois/Fsvd": ((2, C, total), "f", 8),
        "Path1/sources/rejected/seed_coords": ((1, 3), "f", 8),
        "Path1/sources/rejected/kinetic_score": ((1, 1), "f", 8),
        "Path1/sources/rejected/kinetic_n_events": ((1, 1), "i", 4),
        "Path1/sources/spatial/profiles": ((3, 1, H, W), "f", 4),
        "Path1/sources/spatial/coords": ((3, 3), "f", 8),
        "Path1/sources/temporal/dF_ls": ((3, C, total), "f", 8),
        "Path1/sources/temporal/dF_denoised": ((3, C, total), "f", 8),
        "Path1/sources/temporal/events": ((3, C, total), "f", 8),
        "Path1/sources/temporal/F0": ((3, C, total), "f", 8),
        "Path1/sources/temporal/SNR": ((3, 1), "f", 8),
        "Path1/sources/temporal/kinetic_score": ((3, 1), "f", 8),
        "Path1/sources/temporal/kinetic_n_events": ((3, 1), "i", 4),
        "row_major": ((1, 1), "u", 1),
    }
    params = {k for k in s if k.startswith("params/")}
    assert len(params) == 51
    assert {k: v for k, v in s.items() if k not in params} == want


def test_experiment_summary_values(written: tuple[Path, Path, PathResult]) -> None:
    """Check traces at their trials' frames in file channel order.

    Kept sources only; frame records; ROI traces reordered; profiles averaged.
    """
    exp, _, result = written
    e = load_struct_h5(exp)["Path1"]
    o1, o2 = result.trials[1], result.trials[2]()
    kept = [0, 2, 3]
    ls = e["sources"]["temporal"]["dF_ls"]
    # activity channel 2 is analysis channel 0
    np.testing.assert_array_equal(ls[:, 1, :30], o1.activity.ls[0][kept])
    np.testing.assert_array_equal(ls[:, 0, 30:], o2.activity.ls[1][kept])
    np.testing.assert_array_equal(
        e["sources"]["temporal"]["F0"][:, 1, 30:], o2.activity.f0[0][kept]
    )
    np.testing.assert_array_equal(
        e["sources"]["temporal"]["kinetic_score"].ravel(), [0.9, np.nan, 0.5]
    )
    np.testing.assert_array_equal(e["sources"]["temporal"]["SNR"].ravel(), [1.5, np.nan, 6.0])
    np.testing.assert_array_equal(e["sources"]["rejected"]["seed_coords"], [[0, 4, 5]])
    np.testing.assert_array_equal(
        e["visualizations"]["act_im_peaks"],
        [[0, 3, 3], [0, 9, 12], [0, 10, 15]],
    )
    fi = e["frame_info"]
    np.testing.assert_array_equal(fi["trial_num_frames"].ravel(), [0, 30, 40])
    np.testing.assert_array_equal(
        fi["frame_line_idxs"].ravel(),
        np.r_[o1.record.frame_lines, o2.record.frame_lines],
    )
    np.testing.assert_array_equal(
        fi["discard_frames"].ravel().astype(bool),
        np.r_[o1.record.discard, o2.record.discard],
    )
    # trial 2's shift is added to its offline motion
    a = alignment(2)
    first = np.interp(o2.record.frame_lines[0], a.ds_frames, a.motion_c)
    assert fi["offlineXshifts"].ravel()[30] == pytest.approx(first - 2.0)
    assert "offlineZshifts" not in fi
    np.testing.assert_array_equal(fi["trial_alignment_affine"][2], [[1, 0, 1], [0, 1, -2]])
    np.testing.assert_array_equal(e["global"]["F"][:, :30], o1.record.global_f)
    roi_f = e["user_rois"]["F"]
    np.testing.assert_array_equal(roi_f[:, 1, :30], o1.record.roi_f[:, 0])
    np.testing.assert_array_equal(roi_f[:, 0, :30], o1.record.roi_f[:, 1])
    assert list(e["user_rois"]["labels"].ravel()) == ["spine01", "soma"]
    # profiles: mean of the trials' footprints, NaN as 0
    rows, cols = result.plan.selected_pixels()
    fp = (
        np.nan_to_num(o1.activity.footprints[:, kept])
        + np.nan_to_num(o2.activity.footprints[:, kept])
    ) / 2
    prof = e["sources"]["spatial"]["profiles"]
    np.testing.assert_allclose(prof[:, 0, rows, cols].T, fp, rtol=1e-6)
    np.testing.assert_allclose(
        e["sources"]["spatial"]["coords"][:, 1],
        (fp * rows[:, None]).sum(0) / fp.sum(0),
        rtol=1e-5,
    )
    np.testing.assert_array_equal(
        e["visualizations"]["mean_im"][:, 0],
        result.plan.mean_im.transpose(2, 0, 1),
    )


def test_per_trial_summary(written: tuple[Path, Path, PathResult]) -> None:
    """Per-trial images, peaks in the consensus frame, footprints."""
    _, per, result = written
    s = sizes(per)
    assert s["Path1/visualizations/per_trial_mean_im"][0] == (
        N_TRIALS,
        C,
        1,
        H,
        W,
    )
    assert s["Path1/visualizations/per_trial_act_im"][0] == (N_TRIALS, 1, H, W)
    assert s["Path1/visualizations/per_trial_act_im_peaks"][0] == (
        N_TRIALS,
        2,
        3,
    )
    assert s["Path1/sources/spatial/per_trial_profiles"][0] == (
        N_TRIALS,
        3,
        1,
        H,
        W,
    )
    assert s["Path1/sources/temporal/per_trial_SNR"][0] == (N_TRIALS, 3)
    p = load_struct_h5(per)["Path1"]
    v = p["visualizations"]
    assert np.isnan(v["per_trial_mean_im"][0]).all()
    np.testing.assert_array_equal(
        v["per_trial_mean_im"][2, :, 0],
        result.plan.mean_aligned[2].transpose(2, 0, 1),
    )
    np.testing.assert_array_equal(v["per_trial_num_peaks"].ravel(), [1, 0, 2])
    peaks = v["per_trial_act_im_peaks"]
    # trial 0 is not aligned (NaN shift); trial 2 moves by minus its shift
    assert np.isnan(peaks[0, 0, 1:]).all() and peaks[0, 0, 0] == 0
    np.testing.assert_array_equal(peaks[2], [[0, 4, 8], [0, 6, 10]])
    assert np.isnan(peaks[1]).all()
    prof = p["sources"]["spatial"]["per_trial_profiles"]
    assert np.isnan(prof[0]).all()
    rows, cols = result.plan.selected_pixels()
    fp = np.nan_to_num(result.trials[1].activity.footprints[:, [0, 2, 3]])
    np.testing.assert_array_equal(prof[1, :, 0, rows, cols], fp)
    snr = p["sources"]["temporal"]["per_trial_SNR"]
    np.testing.assert_array_equal(snr[1], [1, np.nan, 4])
    # the footprint images are deflated, one chunk per image column
    with h5py.File(per, "r") as f:
        ds = f["Path1/sources/spatial/per_trial_profiles"]
        assert ds.compression == "gzip" and ds.shuffle
        assert ds.chunks == (1,) + ds.shape[1:]

    coords = p["sources"]["spatial"]["per_trial_coords"]
    assert (coords[:, :, 0] == 0).all() and np.isnan(coords[0, :, 1:]).all()


def test_compressed_dataset_splits_large_columns(tmp_path: Path) -> None:
    """A column of images above 1 GiB is split along the last axis."""
    from giant_python.extraction.raster.summary import _Writer

    with h5py.File(tmp_path / "big.h5", "w") as f:
        ds = _Writer(f).create("a/profiles", (3000, 400, 1, 800, 9), np.float32, compressed=True)
        assert ds.shape == (9, 800, 1, 400, 3000)
        assert ds.chunks == (1, 800, 1, 400, 750)
        plain = _Writer(f).create("a/plain", (2, 3), np.float32)
        assert plain.chunks is None and plain.compression is None


def _profile_data(
    dtype: npt.DTypeLike = np.float32, shape: tuple[int, ...] = (10, 6, 1, 4, 7)
) -> np.ndarray:
    """Build a block of per-trial profiles, in the file's orientation.

    The orientation is (cols, rows, 1, sources, trials): mostly zeros, NaN for a trial.

    Returns
    -------
    ndarray
        The block of profiles.
    """
    rng = np.random.default_rng(5)
    data = rng.random(shape).astype(dtype)
    data[data < 0.6] = 0
    data[..., 2] = np.nan
    return data


def _stored(ds: h5py.Dataset) -> dict[tuple[int, ...], tuple[int, bytes]]:
    """Return every chunk of a dataset as stored: {offset: (mask, bytes)}.

    Returns
    -------
    dict of tuple to tuple
        For each chunk's offset, its filter mask and its stored bytes.
    """
    out = {}
    for i in range(ds.id.get_num_chunks()):
        info = ds.id.get_chunk_info(i)
        out[info.chunk_offset] = ds.id.read_direct_chunk(info.chunk_offset)
    return out


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("depth", [None, 3, 7])
def test_deflated_columns_store_what_hdf5_stores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, depth: int | None, dtype: type[np.generic]
) -> None:
    """A shuffled and deflated dataset written chunk by chunk (deflated in threads).

    It stores, chunk for chunk, the bytes that writing the same data
    through h5py's filters stores, and reads back the same values: whole
    chunks, chunks that split the last axis, and a last chunk that
    overhangs it (completed with the zero fill value).
    """
    from giant_python.extraction.raster import summary

    data = _profile_data(dtype)
    chunks = (1, 6, 1, 4, depth or 7)
    opts = {"chunks": chunks, "compression": "gzip", "compression_opts": 1, "shuffle": True}
    direct = []
    write = summary._write_deflated
    monkeypatch.setattr(
        summary,
        "_write_deflated",
        lambda *a: direct.append(a[1]) or write(*a),
    )
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ref = f.create_dataset("ref", data=data, **opts)
        ds = f.create_dataset("x", shape=data.shape, dtype=dtype, **opts)
        summary._profile_blocks(
            ds,
            lambda c0, c1: data[c0:c1],
            cols_per_block=4,
            reversed_order=True,
        )
        assert direct == [0, 4, 8]
        assert ds.chunks == ref.chunks
        stored, want = _stored(ds), _stored(ref)
        assert sorted(stored) == sorted(want)
        assert len(stored) == 10 * -(-7 // chunks[-1])
        for offset, (mask, raw) in want.items():
            assert stored[offset][0] == mask == 0
            assert stored[offset][1] == raw
        assert ds[()].tobytes() == data.tobytes() == ref[()].tobytes()
        plain = f.create_dataset("plain", data=data)
        assert summary._deflated_by_column(plain, data, 10) is None


def _filtered(
    f: h5py.File,
    name: str,
    shape: tuple[int, ...],
    chunks: tuple[int, ...],
    filters: list[str],
    dtype: npt.DTypeLike = np.float32,
    **kw: Any,  # noqa: ANN401
) -> h5py.Dataset:
    """Create a chunked dataset with the filters in the given order.

    (h5py's create_dataset puts shuffle first.)

    Returns
    -------
    h5py.Dataset
        The new dataset.
    """
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk(chunks)
    for name_ in filters:
        if name_ == "shuffle":
            dcpl.set_shuffle()
        elif name_ == "gzip":
            dcpl.set_deflate(1)
        else:
            dcpl.set_fletcher32()
    if "fillvalue" in kw:
        dcpl.set_fill_value(np.array(kw["fillvalue"], dtype))
    if "fill_time" in kw:
        dcpl.set_fill_time(kw["fill_time"])
    maxshape = tuple(h5py.h5s.UNLIMITED if m is None else m for m in kw.get("maxshape", shape))
    space = h5py.h5s.create_simple(shape, maxshape)
    tid = h5py.h5t.py_create(np.dtype(dtype))
    h5py.h5d.create(f.id, name.encode(), tid, space, dcpl=dcpl)
    return f[name]


# what keeps a block from being written chunk by chunk: the block's
# type or shape, the filters, the chunks, the fill (the dataset's last
# chunk overhangs its last axis, 7 by 3)
_GUARDS = {
    "block of another type": {"block": lambda d: d.astype(np.float64)},
    "block to broadcast": {"block": lambda d: d[:, :, :, :1]},
    "deflate then shuffle": {"filters": ["gzip", "shuffle"]},
    "shuffle only": {"filters": ["shuffle"]},
    "deflate only": {"filters": ["gzip"]},
    "with a checksum": {"filters": ["shuffle", "gzip", "fletcher32"]},
    "chunks of several columns": {"chunks": (2, 6, 1, 4, 3)},
    "chunks split in the middle": {"chunks": (1, 3, 1, 4, 3)},
    "nonzero fill, overhanging chunk": {"kw": {"fillvalue": 5.0}},
    "nonzero fill, resized": {"kw": {"fillvalue": 5.0, "maxshape": (10, 6, 1, 4, None)}},
    "fill never written, overhanging chunk": {"kw": {"fill_time": h5py.h5d.FILL_TIME_NEVER}},
}


@pytest.mark.parametrize("case", list(_GUARDS))
def test_deflated_columns_only_where_the_bytes_are_hdf5s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Blocks are written chunk by chunk only into a dataset stored as the writer makes it.

    That is shuffle then deflate, chunks of one column, whole in
    the middle axes, of its own type and shape, and, where the last chunk
    overhangs the last axis, with a zero fill value that is written; any
    other is written through h5py and reads back (and extends) as h5py
    writes it.
    """
    from giant_python.extraction.raster import summary

    data = _profile_data()
    guard = _GUARDS[case]
    block = guard.get("block", lambda d: d)(data)
    filters = guard.get("filters", ["shuffle", "gzip"])
    chunks = guard.get("chunks", (1, 6, 1, 4, 3))
    kw = guard.get("kw", {})
    direct = []
    monkeypatch.setattr(summary, "_write_deflated", lambda *a: direct.append(a[1]))
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ref = _filtered(f, "ref", data.shape, chunks, filters, **kw)
        ref[()] = block
        ds = _filtered(f, "x", data.shape, chunks, filters, **kw)
        assert summary._deflated_by_column(ds, block, 10) is None
        summary._profile_blocks(ds, lambda c0, c1: block[c0:c1], reversed_order=True)
        assert not direct
        assert ds[()].tobytes() == ref[()].tobytes()
        if "maxshape" in kw:
            for d in (ds, ref):
                d.resize(9, axis=4)
            assert ds[()].tobytes() == ref[()].tobytes()
            assert (ds[..., 7:] == 5).all()
    # the same fill with chunks that do not overhang is written directly
    if "kw" in guard:
        with h5py.File(tmp_path / "b.h5", "w") as f:
            whole = _filtered(f, "w", data.shape, (1, 6, 1, 4, 7), filters, **kw)
            assert summary._deflated_by_column(whole, data, 10) == 1


@pytest.mark.parametrize("kind", ["one-dimensional", "strings"])
def test_deflated_columns_only_of_images_of_numbers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """A one-dimensional dataset and one of variable-length strings are written through h5py.

    Even shuffled and deflated in chunks of one index, they are written through h5py
    (same values), not chunk by chunk.
    """
    from giant_python.extraction.raster import summary

    if kind == "one-dimensional":
        block = np.arange(10, dtype=np.float32)
        dtype = np.float32
    else:
        dtype = h5py.string_dtype()
        block = np.array([f"s{i}" for i in range(10)], dtype=dtype)
    direct = []
    monkeypatch.setattr(summary, "_write_deflated", lambda *a: direct.append(a[1]))
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ds = f.create_dataset(
            "x",
            shape=(10,),
            dtype=dtype,
            chunks=(1,),
            compression="gzip",
            compression_opts=1,
            shuffle=True,
        )
        assert summary._deflated_by_column(ds, block, 10) is None
        summary._profile_blocks(ds, lambda c0, c1: block[c0:c1], reversed_order=True)
        assert not direct
        got = ds.asstr()[()] if kind == "strings" else ds[()]
        assert list(got) == list(block)


def test_deflating_threads_sizing_rule_and_chunks_in_flight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sizing rule: the deflating threads are chosen from the chunk's size.

    They are chosen so that the estimate of four chunk sizes per thread fits the 4
    GiB target (an estimate the scheduling aims at; buffers are not
    measured here). The chunks in flight: no more than 2 x threads chunks
    are deflated ahead of a slow write.
    """
    import threading
    import time

    from giant_python.extraction.raster import summary

    gib = 2**30
    assert summary._deflate_threads(2**20) == 8
    assert summary._deflate_threads(128 * 2**20) == 8
    assert summary._deflate_threads(256 * 2**20) == 4
    assert summary._deflate_threads(gib) == 1
    assert summary._deflate_threads(3 * gib) == 1
    for size in (2**20, 100 * 2**20, 300 * 2**20, gib):
        n = summary._deflate_threads(size)
        assert 4 * n * size <= summary._DEFLATE_MEMORY  # the estimate

    deflated = []
    shuffled = summary._shuffled
    lock = threading.Lock()

    def count(*a: Any) -> np.ndarray:  # noqa: ANN401
        """Count the chunks given to zlib.

        Returns
        -------
        ndarray
            What the original _shuffled returns for the same arguments.
        """
        with lock:
            deflated.append(1)
        return shuffled(*a)

    monkeypatch.setattr(summary, "_shuffled", count)
    seen = []

    class SlowID:
        """Stands for a dataset's id: its first write is slow."""

        def write_direct_chunk(self, offset: tuple[int, ...], stored: bytes) -> None:
            """Note the chunks deflated by the end of the write."""
            if not seen:
                time.sleep(0.3)
            seen.append(len(deflated))

    class Fake:
        """Stands for a dataset of 64 columns."""

        chunks = (1, 6, 1, 4, 7)
        id = SlowID()

    block = _profile_data(shape=(64, 6, 1, 4, 7))
    summary._write_deflated(Fake(), 0, block, 1)
    assert seen[0] <= 2 * summary._DEFLATE_THREADS < 64
    assert len(seen) == 64 and len(deflated) == 64


def test_short_trial_and_no_peaks(tmp_path: Path) -> None:
    """A trial loaded but not extracted adds frames, no sources.

    Without
    per-trial peaks the peak fields are left out.
    """
    plan = make_plan()
    result = PathResult(
        plan=plan,
        trials=[None, outcome(1, plan.n_pixels, extracted=False), None],
        alignment=[None, alignment(1), None],
    )
    kinetics_test(result, 0.024, 200.0, 0.2)
    exp, per = tmp_path / "e.h5", tmp_path / "p.h5"
    write_summaries(exp, per, [result], {"x": 1.0}, N_TRIALS, C, 1)
    e = load_struct_h5(exp)
    assert "sources" not in e["Path1"]
    assert e["Path1"]["frame_info"]["trial_num_frames"].ravel().tolist() == [
        0,
        30,
        0,
    ]
    assert e["Path1"]["global"]["F"].shape == (C, 30)
    assert "user_rois" not in e["Path1"]
    assert "Z_depths" not in e["Path1"]
    p = load_struct_h5(per)["Path1"]
    assert "per_trial_num_peaks" not in p["visualizations"]
    assert "sources" not in p


def test_trial_without_sources_is_nan(tmp_path: Path) -> None:
    """Frames of a trial loaded but not extracted are NaN in the sources' traces.

    That is when other trials have sources.
    """
    plan = make_plan()
    result = PathResult(
        plan=plan,
        trials=[
            None,
            outcome(1, plan.n_pixels, extracted=False),
            outcome(2, plan.n_pixels),
        ],
        alignment=[None, alignment(1), alignment(2)],
    )
    kinetics_test(result, 0.024, 200.0, 0.0)
    exp, per = tmp_path / "e.h5", tmp_path / "p.h5"
    write_summaries(exp, per, [result], {"x": 1.0}, N_TRIALS, C, 1)
    temporal = load_struct_h5(exp)["Path1"]["sources"]["temporal"]
    for key in ("dF_ls", "dF_denoised", "events", "F0"):
        assert np.isnan(temporal[key][:, :, :30]).all()
        assert not np.isnan(temporal[key][:, 0, 30:]).all()
    snr = load_struct_h5(per)["Path1"]["sources"]["temporal"]["per_trial_SNR"]
    assert np.isnan(snr[1]).all()


def test_nearest_interpolation() -> None:
    """MATLAB's interp1 'nearest' with 'extrap': ties go right."""
    ds = np.array([1.0, 5.0, 9.0])
    v = np.array([10.0, 20.0, 30.0])
    np.testing.assert_array_equal(_nearest(ds, v, [0, 2, 3, 4, 7, 12]), [10, 10, 20, 20, 30, 30])
    np.testing.assert_array_equal(_nearest(ds[:1], v[:1], [0, 4]), [10, 10])


def test_evidence_test_removes_weak_sources(tmp_path: Path) -> None:
    """With min_snr the weak sources are removed with the kinetics test's.

    Those are the sources whose SNR averaged over trials is below it,
    and they are marked in the summary; the
    SNR of a source without one (NaN) does not judge it.
    """
    plan = make_plan()
    result = PathResult(
        plan=plan,
        trials=[None, outcome(1, plan.n_pixels), outcome(2, plan.n_pixels)],
        alignment=[None, alignment(1), alignment(2)],
    )
    kin = kinetics_test(result, 0.024, 200.0, 0.0, min_snr=3.5)
    # SNR per trial [1, 2, nan, 4] * t: means 1.5, 3, nan, 6
    np.testing.assert_allclose(kin.snr, [1.5, 3.0, np.nan, 6.0])
    np.testing.assert_array_equal(kin.weak, [True, True, False, False])
    np.testing.assert_array_equal(kin.keep, [False, False, True, True])
    exp, per = tmp_path / "e.h5", tmp_path / "p.h5"
    write_summaries(exp, per, [result], {"x": 1.0}, N_TRIALS, C, 1)
    rej = load_struct_h5(exp)["Path1"]["sources"]["rejected"]
    np.testing.assert_array_equal(rej["weak"].ravel(), [1, 1])
    np.testing.assert_allclose(rej["SNR"].ravel(), [1.5, 3.0])
    off = kinetics_test(result, 0.024, 200.0, 0.0)
    assert off.weak is None and off.keep.all()


def test_evidence_test_event_rate(tmp_path: Path) -> None:
    """The min_event_rate compares each source's kinetics events per minute with the rate.

    The events per minute are of its frames, and the summary records the rejected
    sources' rates.
    """
    plan = make_plan()
    result = PathResult(
        plan=plan,
        trials=[None, outcome(1, plan.n_pixels), outcome(2, plan.n_pixels)],
        alignment=[None, alignment(1), alignment(2)],
    )
    minutes = (FRAMES[1] + FRAMES[2]) / 200.0 / 60.0
    kin = kinetics_test(result, 0.024, 200.0, 0.0, min_event_rate=1e6)
    np.testing.assert_allclose(kin.event_rate, kin.n_events / minutes)
    assert kin.weak.all() and not kin.keep.any()
    exp, per = tmp_path / "e.h5", tmp_path / "p.h5"
    write_summaries(exp, per, [result], {"x": 1.0}, N_TRIALS, C, 1)
    rej = load_struct_h5(exp)["Path1"]["sources"]["rejected"]
    np.testing.assert_allclose(rej["event_rate"].ravel(), kin.event_rate)
    np.testing.assert_array_equal(rej["weak"].ravel(), [1, 1, 1, 1])
    kin = kinetics_test(result, 0.024, 200.0, 0.0, min_event_rate=1e-9)
    np.testing.assert_array_equal(kin.weak, kin.n_events == 0)


def test_evidence_test_judges_weak_seeds_only() -> None:
    """With judge_below the evidence test judges only the weaker sources.

    Those are the sources whose
    seed height in the plan's combined image is below it.
    """
    from giant_python.extraction.raster.seeding import seed_heights

    plan = make_plan()
    result = PathResult(
        plan=plan,
        trials=[None, outcome(1, plan.n_pixels), outcome(2, plan.n_pixels)],
        alignment=[None, alignment(1), alignment(2)],
    )
    h = seed_heights(plan.act_im, plan.source_rows, plan.source_cols)
    cut = float(np.median(h))
    kin = kinetics_test(result, 0.024, 200.0, 0.0, min_event_rate=1e6, judge_below=cut)
    np.testing.assert_allclose(kin.seed_height, h)
    np.testing.assert_array_equal(kin.weak, ~(h >= cut))
    assert kin.weak.any() and not kin.weak.all()
    np.testing.assert_array_equal(kin.keep, h >= cut)
    every = kinetics_test(result, 0.024, 200.0, 0.0, min_event_rate=1e6)
    assert every.weak.all() and every.seed_height is None


def test_evidence_events_skipped_without_counts() -> None:
    """The event criterion judges nothing when the kinetics test cannot count events.

    That is with a decay under 3 frames; the SNR criterion still does.
    """
    plan = make_plan()
    result = PathResult(
        plan=plan,
        trials=[None, outcome(1, plan.n_pixels), outcome(2, plan.n_pixels)],
        alignment=[None, alignment(1), alignment(2)],
    )
    kin = kinetics_test(result, 0.005, 200.0, 0.0, min_event_rate=3.0)
    assert not kin.weak.any() and kin.keep.all()
    assert np.isnan(kin.event_rate).all()
    kin = kinetics_test(result, 0.005, 200.0, 0.0, 3.5, 3.0)
    np.testing.assert_array_equal(kin.weak, [True, True, False, False])


def test_frame_offset_is_written_and_added_to_the_offline_shifts(tmp_path: Path) -> None:
    """With trials that start at different raster positions, the summary holds their offsets.

    The ROIs changed, the summary holds each trial's offset, the typed reader
    returns it, and the offline motion of a trial is its registration's
    motion plus the plan's shift plus the offset; without an offset the
    dataset is left out and the reader gives None.
    """
    from giant_python.models.experiment_summary import ExperimentSummary

    def write(offset: np.ndarray | None, name: str) -> tuple[Path, PathResult]:
        """Write the summary of one path whose plan has this frame offset.

        Returns
        -------
        tuple of (Path, PathResult)
            The experiment summary's file and the path's result.
        """
        plan = make_plan()
        plan.frame_offset = offset
        result = PathResult(
            plan=plan,
            trials=[
                None,
                outcome(1, plan.n_pixels),
                outcome(2, plan.n_pixels),
            ],
            alignment=[None, alignment(1), alignment(2)],
        )
        kinetics_test(result, 0.024, 200.0, 0.2)
        exp = tmp_path / f"{name}.h5"
        write_summaries(
            exp,
            tmp_path / f"{name}_p.h5",
            [result],
            {"x": 1.0},
            N_TRIALS,
            C,
            1,
        )
        return exp, result

    offset = np.array([[0, 0], [0, 0], [3, 49]])
    plain, _ = write(None, "plain")
    exp, result = write(offset, "offset")
    fi0 = load_struct_h5(plain)["Path1"]["frame_info"]
    fi = load_struct_h5(exp)["Path1"]["frame_info"]
    assert "trial_frame_offset" not in fi0
    np.testing.assert_array_equal(fi["trial_frame_offset"], offset)
    # trial 1 (no offset) is unchanged; trial 2's frames (from frame 30)
    # are moved by exactly its offset, columns in X and rows in Y
    x0, x = fi0["offlineXshifts"].ravel(), fi["offlineXshifts"].ravel()
    y0, y = fi0["offlineYshifts"].ravel(), fi["offlineYshifts"].ravel()
    np.testing.assert_array_equal(x[:30], x0[:30])
    np.testing.assert_array_equal(y[:30], y0[:30])
    np.testing.assert_allclose(x[30:] - x0[30:], 49, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y[30:] - y0[30:], 3, rtol=0, atol=1e-12)
    a = alignment(2)
    lines = result.trials[2].record.frame_lines
    first = np.interp(lines[0], a.ds_frames, a.motion_c)
    assert x[30] == pytest.approx(first - 2.0 + 49)
    # the typed reader
    info = ExperimentSummary.from_h5(exp).paths[0].frame_info
    np.testing.assert_array_equal(info.trial_frame_offset, offset)
    assert "trial_frame_offset" in info.to_dict()
    none = ExperimentSummary.from_h5(plain).paths[0].frame_info
    assert none.trial_frame_offset is None

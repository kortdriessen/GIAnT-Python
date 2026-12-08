"""ExperimentSummary.from_h5 / to_h5 on raster SILo's and BandSILo's summaries.

Raster SILo's experiment summary is column-major (GIAnT-MATLAB's layout);
BandSILo's schema is also covered.
"""

import dataclasses
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.extraction.raster import spots as sp
from giant_python.extraction.raster.kinetics import KineticsTest
from giant_python.extraction.raster.summary import (
    PathResult,
    _Writer,
    write_summaries,
)
from giant_python.io.hdf5 import load_struct_h5
from giant_python.models.experiment_summary import (
    ExperimentSummary,
    FrameInfo,
    PathSummary,
    Source,
    Visualizations,
)
from giant_python.models.params import SiloParams
from giant_python.pipeline.silo_spots import _write as write_spots

from .test_raster_summary import (  # noqa: F401  (fixture)
    FRAMES,
    N_TRIALS,
    C,
    H,
    W,
    alignment,
    make_plan,
    outcome,
    written,
)

TOTAL = sum(FRAMES.values())


def _children(a: object, b: object, where: str) -> list[tuple[object, object, str]]:
    """Pairs of the members of two containers (dataclass, dict, list).

    Returns
    -------
    list[tuple[object, object, str]]
        One (member of a, member of b, location) triple per member.
    """
    if dataclasses.is_dataclass(a):
        assert type(a) is type(b), where
        return [
            (getattr(a, f.name), getattr(b, f.name), f"{where}.{f.name}")
            for f in dataclasses.fields(a)
            if not f.name.startswith("_")
        ]
    if isinstance(a, dict):
        assert set(a) == set(b), where
        return [(a[k], b[k], f"{where}[{k}]") for k in a]
    assert len(a) == len(b), where
    return [(x, y, f"{where}[{i}]") for i, (x, y) in enumerate(zip(a, b))]


def _equal(a: object, b: object, where: str = "summary") -> None:
    """Two models hold the same values (NaN equal to NaN)."""
    if dataclasses.is_dataclass(a) or isinstance(a, (dict, list, tuple)):
        for x, y, w in _children(a, b, where):
            _equal(x, y, w)
    elif a is None or b is None:
        assert a is None and b is None, where
    elif isinstance(a, str):
        assert a == b, where
    else:
        x, y = np.asarray(a), np.asarray(b)
        assert x.shape == y.shape, where
        if x.dtype.kind in "fc" or y.dtype.kind in "fc":
            np.testing.assert_array_equal(x, y, err_msg=where)
        else:
            assert np.array_equal(x, y), where


def test_from_h5_reads_a_raster_summary(written: tuple[Path, Path, PathResult]) -> None:  # noqa: F811
    """A raster summary loads with the dimension order of the README.

    It loads with its values, its kinetics and rejected sources, and no
    offlineZshifts.
    """
    exp, _, _result = written
    s = ExperimentSummary.from_h5(exp)
    raw = load_struct_h5(exp)["Path1"]
    assert [p.path_index for p in s.paths] == [0]  # Path2 was None
    p = s.paths[0]
    assert len(p.sources) == 3
    src = p.sources[1]
    assert src.profile.shape == (1, H, W)
    assert src.df_ls.shape == src.events.shape == (C, TOTAL)
    np.testing.assert_array_equal(src.f0, raw["sources"]["temporal"]["F0"][1])
    np.testing.assert_array_equal([x.snr for x in p.sources], [1.5, np.nan, 6.0])
    np.testing.assert_array_equal([x.kinetic_score for x in p.sources], [0.9, np.nan, 0.5])
    assert [x.kinetic_n_events for x in p.sources] == [10, 2, 6]
    assert all(x.spot_id is None for x in p.sources)
    assert p.frame_info.offlineZshifts is None
    assert p.frame_info.offlineXshifts.shape == (TOTAL, 1)
    np.testing.assert_array_equal(p.frame_info.trial_alignment_affine[2], [[1, 0, 1], [0, 1, -2]])
    assert p.frame_info.trial_alignment_displacement is None
    np.testing.assert_array_equal(p.rejected["seed_coords"], [[0, 4, 5]])
    assert p.rejected["kinetic_score"].shape == (1, 1)
    assert [r.label for r in p.user_rois] == ["spine01", "soma"]
    assert p.annotation_enabled
    assert p.user_rois[0].mask.shape == (1, H, W)
    assert p.user_rois[1].f.shape == (C, TOTAL)
    assert p.visualizations.mean_im.shape == (C, 1, H, W)
    assert p.visualizations.act_im.shape == (1, H, W)
    np.testing.assert_array_equal(
        p.visualizations.act_im_peaks, [[0, 3, 3], [0, 9, 12], [0, 10, 15]]
    )
    assert p.visualizations.f0_im is None
    assert p.global_f.shape == (C, TOTAL)
    np.testing.assert_array_equal(p.z_depths, [[-18.75]])
    assert p.spots is None
    assert s.params["activityChannel"] == 2
    assert s.attrs == {}


def test_paths_without_sources_rois_or_depth(tmp_path: Path) -> None:
    """A path whose sources were all removed, without annotations and an unknown depth.

    It sits beside one with sources (in Path2).
    """
    plan = make_plan()
    n_px = plan.n_pixels

    def result(keep: list[bool]) -> PathResult:
        """One path of the plan, with the kinetics' keep.

        Returns
        -------
        PathResult
            The path's result, with a kinetics test whose keep is keep.
        """
        r = PathResult(
            plan=plan,
            trials=[None, outcome(1, n_px), outcome(2, n_px)],
            alignment=[None, alignment(1), alignment(2)],
            roi_labels=[],
            roi_masks=[],
        )
        r.kinetics = KineticsTest(
            keep=np.asarray(keep),
            score=np.array([0.9, 0.1, 0.4, 0.5]),
            n_events=np.array([10, 7, 2, 6]),
        )
        return r

    params = SiloParams(f0_im_trim_s=None).to_matlab(C, 80.0, 4, "a", "b")
    exp = tmp_path / "experiment_summary.h5"
    write_summaries(
        exp,
        tmp_path / "per.h5",
        [result([False] * 4), result([True, True, False, True])],
        params,
        N_TRIALS,
        C,
        1,
    )
    s = ExperimentSummary.from_h5(exp)
    none, some = s.paths
    assert (none.path_index, some.path_index) == (0, 1)
    assert none.sources == [] and none.user_rois == []
    assert not none.annotation_enabled
    assert none.visualizations.act_im_peaks is None
    assert none.z_depths is None
    assert none.rejected["seed_coords"].shape == (4, 3)
    assert none.global_f.shape == (C, TOTAL)
    assert len(some.sources) == 3
    assert [x.kinetic_n_events for x in some.sources] == [10, 7, 6]
    # a model without sources is written in the band schema and read back
    out = tmp_path / "band.h5"
    s.to_h5(out)
    back = ExperimentSummary.from_h5(out)
    assert back.paths[0].sources == []
    assert back.paths[0].z_depths is None
    _equal(back.paths[1], some)


def _annotated(exp: Path) -> None:
    """Add raster extras to the written summary, as raster SILo writes them.

    The extras are a spot annotation, a baseline image, a displacement field
    and root attributes.
    """
    lab = np.array([0, 1, 0])  # sources 1 and 3 form a spot
    out = [
        sp.SpotResult(
            np.array([0, 2]),
            "merge",
            event_corr=0.6,
            n_events=20,
            K=1,
            power=0.4,
            cloud_major=0.3,
            cloud_minor=0.2,
            bic_gain=-3.0,
            center=np.array([6.0, 7.5]),
        ),
        sp.SpotResult(np.array([1]), "single", center=np.array([9.0, 12.0])),
    ]
    write_spots(exp, "Path1", lab, out, sp.SpotSettings())
    rng = np.random.default_rng(4)
    with h5py.File(exp, "a") as f:
        ew = _Writer(f)
        ew.put("Path1/visualizations/F0_im", rng.random((C, 1, H, W)))
        ew.put(
            "Path1/frame_info/trial_alignment_displacement",
            rng.random((N_TRIALS, 2, H, W)).astype(np.float32),
        )
        f.attrs["baseline_source"] = "network"
        f.attrs["network_baseline"] = json.dumps({"path1_trial0002": {}})


def test_spot_annotation_and_raster_extras(written: tuple[Path, Path, PathResult]) -> None:  # noqa: F811
    """The spot annotation with its attributes, and the summary's raster extras.

    These are each source's spot, the baseline image, the displacement field
    and the root attributes.
    """
    exp, _, _ = written
    _annotated(exp)
    s = ExperimentSummary.from_h5(exp)
    p = s.paths[0]
    assert [x.spot_id for x in p.sources] == [1, 2, 1]
    spots = p.spots
    assert spots["labels"] == list(sp.LABELS)
    assert spots["settings"]["link_px"] == 2.5
    assert spots["label"].shape == (2, 1)
    names = [spots["labels"][i] for i in spots["label"].ravel()]
    assert names == ["merge", "single"]
    np.testing.assert_array_equal(spots["n_sources"].ravel(), [2, 1])
    np.testing.assert_array_equal(spots["event_corr"].ravel()[:1], [0.6])
    assert p.visualizations.f0_im.shape == (C, 1, H, W)
    assert p.frame_info.trial_alignment_displacement.shape == (
        N_TRIALS,
        2,
        H,
        W,
    )
    assert s.attrs["baseline_source"] == "network"
    assert json.loads(s.attrs["network_baseline"]) == {"path1_trial0002": {}}


def test_raster_round_trip(
    written: tuple[Path, Path, PathResult],  # noqa: F811
    tmp_path: Path,
) -> None:
    """A raster model written with to_h5 reads back as the same model.

    to_h5 writes BandSILo's row-major schema plus the raster fields, and
    refuses to add paths to the column-major file.
    """
    exp, _, _ = written
    _annotated(exp)
    s = ExperimentSummary.from_h5(exp)
    out = tmp_path / "rewritten.h5"
    s.to_h5(out)
    with h5py.File(out, "r") as f:
        assert int(np.asarray(f["row_major"][()]).ravel()[0]) == 1
        assert "offlineZshifts" not in f["Path1/frame_info"]
        assert f["Path1/sources/spots"].attrs["labels"]
    _equal(ExperimentSummary.from_h5(out), s)
    with pytest.raises(ValueError, match="column-major"):
        s.to_h5(exp)


def _band_summary() -> ExperimentSummary:
    """Build a BandSILo-like model: every band field, no raster field.

    Returns
    -------
    ExperimentSummary
        A summary of one path with two sources and random values.
    """
    rng = np.random.default_rng(9)
    n, frames, ch = 2, 12, 2
    sources = [
        Source(
            profile=rng.random((1, H, W)).astype(np.float32),
            coords=np.array([0, 3 + j, 4 + j], np.int32),
            df_ls=rng.random((ch, frames)),
            df_denoised=rng.random((ch, frames)),
            events=rng.random((ch, frames)),
            f0=rng.random((ch, frames)),
            snr=np.float64(2.0 + j),
        )
        for j in range(n)
    ]
    col = np.arange(frames, dtype=float).reshape(-1, 1)
    frame_info = FrameInfo(
        trial_num_frames=np.array([[5], [7]]),
        discard_frames=np.zeros((frames, 1), bool),
        frame_line_idxs=np.arange(1, frames + 1).reshape(-1, 1),
        offlineXshifts=col,
        offlineYshifts=-col,
        offlineZshifts=0 * col,
        onlineXshifts=col,
        onlineYshifts=col,
        onlineZshifts=col,
    )
    path = PathSummary(
        path_index=0,
        sources=sources,
        visualizations=Visualizations(
            mean_im=rng.random((ch, 1, H, W)),
            act_im=rng.random((1, H, W)),
            act_im_peaks=np.array([[0, 3, 4], [0, 4, 5], [0, 9, 9]]),
        ),
        frame_info=frame_info,
        global_f=rng.random((ch, frames)),
        z_depths=np.array([12.5]),
    )
    return ExperimentSummary(paths=[path], params={"analyzeHz": 100.0})


BAND_DATASETS = {
    "row_major",
    "params/analyzeHz",
    "Path1/Z_depths",
    "Path1/sources/spatial/profiles",
    "Path1/sources/spatial/coords",
    "Path1/sources/temporal/dF_ls",
    "Path1/sources/temporal/dF_denoised",
    "Path1/sources/temporal/events",
    "Path1/sources/temporal/F0",
    "Path1/sources/temporal/SNR",
    "Path1/frame_info/trial_num_frames",
    "Path1/frame_info/discard_frames",
    "Path1/frame_info/frame_line_idxs",
    "Path1/frame_info/offlineXshifts",
    "Path1/frame_info/offlineYshifts",
    "Path1/frame_info/offlineZshifts",
    "Path1/frame_info/onlineXshifts",
    "Path1/frame_info/onlineYshifts",
    "Path1/frame_info/onlineZshifts",
    "Path1/global/F",
    "Path1/visualizations/act_im",
    "Path1/visualizations/mean_im",
    "Path1/visualizations/act_im_peaks",
    "Path1/user_rois/mask",
    "Path1/user_rois/F",
    "Path1/user_rois/Fsvd",
    "Path1/user_rois/labels",
}


def test_band_schema_unchanged(tmp_path: Path) -> None:
    """A BandSILo model writes exactly the band datasets and reads back unchanged.

    It writes no raster field and no root attribute.
    """
    s = _band_summary()
    out = tmp_path / "band.h5"
    s.to_h5(out)
    names = set()
    with h5py.File(out, "r") as f:
        f.visititems(lambda name, obj: names.add(name) if isinstance(obj, h5py.Dataset) else None)
        assert dict(f.attrs) == {}
        assert dict(f["Path1/user_rois"].attrs) == {"annotation_enabled": False}
    assert names == BAND_DATASETS
    back = ExperimentSummary.from_h5(out)
    p = back.paths[0]
    assert p.rejected == {} and p.spots is None and back.attrs == {}
    assert p.visualizations.f0_im is None
    assert all(x.kinetic_score is None for x in p.sources)
    _equal(p.sources, s.paths[0].sources)
    _equal(p.frame_info, s.paths[0].frame_info)
    np.testing.assert_array_equal(p.z_depths, [[12.5]])


def test_partial_raster_scalars_are_refused(tmp_path: Path) -> None:
    """A raster field set for some sources only cannot be written."""
    s = _band_summary()
    s.paths[0].sources[0].kinetic_score = 0.5
    with pytest.raises(ValueError, match="kinetic_score"):
        s.to_h5(tmp_path / "x.h5")


def test_raster_round_trip_without_snr(
    written: tuple[Path, Path, PathResult],  # noqa: F811
    tmp_path: Path,
) -> None:
    """A raster file without SNR (no trial gave one) stays without it."""
    exp, _, _ = written
    with h5py.File(exp, "a") as f:
        del f["Path1/sources/temporal/SNR"]
    s = ExperimentSummary.from_h5(exp)
    assert all(x.snr is None for x in s.paths[0].sources)
    out = tmp_path / "rewritten.h5"
    s.to_h5(out)
    with h5py.File(out, "r") as f:
        assert "SNR" not in f["Path1/sources/temporal"]
    _equal(ExperimentSummary.from_h5(out), s)
    # a model built in memory with no SNR still gets NaN, as before
    band = _band_summary()
    for x in band.paths[0].sources:
        x.snr = None
    band.to_h5(tmp_path / "band.h5")
    with h5py.File(tmp_path / "band.h5", "r") as f:
        assert np.isnan(f["Path1/sources/temporal/SNR"][()]).all()


def test_raster_path_without_frames(tmp_path: Path) -> None:
    """A raster path without frames (no trial loaded) is written back and reads the same.

    It has no global trace, no sources and ROI masks without traces.
    """
    plan = make_plan()
    result = PathResult(
        plan=plan,
        trials=[None, None, None],
        alignment=[None, None, None],
        roi_labels=["soma"],
        roi_masks=[np.ones((H, W), bool)],
    )
    params = SiloParams(f0_im_trim_s=None).to_matlab(C, 80.0, 4, "a", "b")
    exp = tmp_path / "experiment_summary.h5"
    write_summaries(exp, tmp_path / "per.h5", [result], params, N_TRIALS, C, 1)
    s = ExperimentSummary.from_h5(exp)
    p = s.paths[0]
    assert p.global_f is None and p.sources == []
    assert [r.label for r in p.user_rois] == ["soma"]
    assert p.user_rois[0].f is None and p.user_rois[0].fsvd is None
    assert p.user_rois[0].mask.shape == (1, H, W)
    np.testing.assert_array_equal(p.frame_info.trial_num_frames.ravel(), 0)
    out = tmp_path / "rewritten.h5"
    s.to_h5(out)
    with h5py.File(out, "r") as f:
        assert f["Path1/sources/temporal/dF_ls"].shape == (0, C, 0)
        assert "F" not in f["Path1/user_rois"]
        assert f["Path1/user_rois/mask"].shape == (1, 1, H, W)
        assert "global" not in f["Path1"]
    _equal(ExperimentSummary.from_h5(out), s)


def test_files_without_the_flag_are_refused(tmp_path: Path) -> None:
    """A nonempty file without /row_major reads as column-major: refused.

    A new (empty) file is made row-major.
    """
    old = tmp_path / "old.h5"
    with h5py.File(old, "w") as f:
        f["Path1/Z_depths"] = np.zeros((1, 1))
    with pytest.raises(ValueError, match="no /row_major"):
        _band_summary().to_h5(old)
    new = tmp_path / "new.h5"
    h5py.File(new, "w").close()
    _band_summary().to_h5(new)
    with h5py.File(new, "r") as f:
        assert int(np.asarray(f["row_major"][()]).ravel()[0]) == 1


def test_partial_roi_traces_are_refused(tmp_path: Path) -> None:
    """ROIs of which only some have a trace cannot be written."""
    from giant_python.models.experiment_summary import UserRoi

    s = _band_summary()
    p = s.paths[0]
    p.annotation_enabled = True
    mask = np.ones((1, H, W), bool)
    p.user_rois = [
        UserRoi(label="a", mask=mask, f=p.global_f.copy()),
        UserRoi(label="b", mask=mask),
    ]
    with pytest.raises(ValueError, match="UserRoi.f"):
        s.to_h5(tmp_path / "x.h5")

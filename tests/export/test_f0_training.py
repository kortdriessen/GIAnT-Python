"""F0 training-data export (giant export-f0) on a synthetic SILo run."""

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from giant_python.cli import main
from giant_python.export import f0_qc
from giant_python.export.f0_training import ExportOptions, export_run

from ..viewer.synthetic import BASELINE, CENTRES, N_TRIALS, write_session

N80 = 600


@pytest.fixture(scope="module", params=["rigid", "patchwise"])
def session(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Build a synthetic session (rigid or patchwise maps) of 600 frames.

    Returns
    -------
    dict[str, Any]
        The session written by write_session: its run, motion-correction and baseline
        folders.
    """
    root = tmp_path_factory.mktemp(f"syn_{request.param}")
    return write_session(root, request.param, n80=N80)


def _export(
    syn: dict[str, Any],
    out: Path,
    **kw: object,
) -> dict:
    """Export the synthetic run with the given options.

    Returns
    -------
    dict
        The export summary from export_run, including the per-trial records (trials).
    """
    return export_run(
        syn["run"],
        out,
        syn["run"] / "trial_table.h5",
        syn["moco"],
        syn["base"],
        options=ExportOptions(**kw),
        log=lambda line: None,
    )


def test_layout_matches_the_training_reader(session: dict[str, Any], tmp_path: Path) -> None:
    """Datasets, shapes, dtypes and attributes as slap2_f0.io.TrialFile reads them.

    The reader is not a dependency: its contract is checked here.
    """
    s = _export(session, tmp_path, kernel="exporter")
    assert [q["trial"] for q in s["trials"]] == [1, 2]
    for q in s["trials"]:
        assert "error" not in q
        with h5py.File(q["file"], "r") as f:
            n_ch, T, R, C = f["movie"].shape
            assert (n_ch, T) == (1, N80) and f["movie"].dtype == np.float32
            assert f["activity"].shape == f["movie"].shape
            for m in ("valid", "labeled", "footprint_support"):
                assert f[f"mask/{m}"].shape == (R, C)
                assert f[f"mask/{m}"].dtype == np.uint8
            assert f["mean_image"].shape == (1, R, C)
            assert f["varfac"].shape == (R, C)
            for k in ("discard", "valid_mean", "rec_neg_err"):
                assert f[f"frame/{k}"].shape == (T,)
            assert f["sources/peak_row"].shape == (CENTRES.shape[0],)
            for k in (
                "label",
                "path",
                "trial",
                "peakR",
                "nSources",
                "alignHz",
                "channels",
                "activityChannel",
                "activityGain",
                "kernel",
                "exporter",
            ):
                assert k in f.attrs
            assert int(f.attrs["trial"]) == q["trial"]
            # the stem of the trial's registration files, as the summary
            stem = f.attrs["registrationStem"]
            assert stem == q["registrationStem"]
            assert stem.endswith(f"T{q['trial']}DMD{q['path']}")
            assert f["movie"].chunks == (1, 256, min(64, R), min(64, C))
        name = Path(q["file"])
        assert (name.parent.name, name.name) == (
            "Path1",
            f"trial_{q['trial']:03d}.h5",
        )


def test_target_is_the_baseline(session: dict[str, Any], tmp_path: Path) -> None:
    """With the movie's own kernel and cubic placement the noiseless target is the baseline.

    The target (movie - activity) is the baseline to 2% of the activity's
    peak; QC says the activity matches the movie.
    """
    s = _export(session, tmp_path, kernel="exporter", interp="cubic")
    for q in s["trials"]:
        with h5py.File(q["file"], "r") as f:
            m, a = f["movie"][0], f["activity"][0]
            sup = f["mask/footprint_support"][()].astype(bool)
        res = (m - a - BASELINE)[:, sup]
        assert np.nanmax(np.abs(res)) < 0.02 * a.max()
        assert q["peakR"] > 0.99 and q["diskR"] > 0.99
        assert q["diskSlope"] == pytest.approx(1.0, abs=0.01)
        assert q["peakSlope"] == pytest.approx(1.0, abs=0.02)
        assert abs(q["eventResidualFraction"]) < 0.02
        assert q["blurShapeRatio"] == pytest.approx(1.0, abs=0.02)
        assert q["targetOverBaselineSupport"] == pytest.approx(1.0, abs=1e-3)


def test_linear_placement_blurs_the_peaks(session: dict[str, Any], tmp_path: Path) -> None:
    """Bilinear placement keeps the flux but lowers the peak pixels (the viewer's rendering).

    Cubic placement keeps both.
    """
    lin = _export(session, tmp_path / "lin", kernel="exporter")
    cub = _export(session, tmp_path / "cub", kernel="exporter", interp="cubic")
    for a, b in zip(lin["trials"], cub["trials"]):
        assert a["diskSlope"] == pytest.approx(b["diskSlope"], abs=0.02)
        assert a["blurShapeRatio"] > b["blurShapeRatio"]
        assert a["eventResidualFraction"] > b["eventResidualFraction"]


def test_exact_kernel_is_sharper(session: dict[str, Any], tmp_path: Path) -> None:
    """The exact kernel keeps the activity's total and sharpens its peaks.

    The peaks are compared against the MATLAB exporter's kernel.
    """
    e = _export(session, tmp_path / "e", kernel="exporter", interp="cubic")
    x = _export(session, tmp_path / "x", kernel="exact", interp="cubic")
    for qe, qx in zip(e["trials"], x["trials"]):
        assert qx["kernelR"] == pytest.approx((54 / 134) ** 2)
        assert np.isnan(qe["kernelR"]) or qe["kernelR"] == 0
        with (
            h5py.File(qe["file"], "r") as fe,
            h5py.File(qx["file"], "r") as fx,
        ):
            ae, ax = fe["activity"][0], fx["activity"][0]
        assert ax.sum() == pytest.approx(ae.sum(), rel=0.02)
        assert ax.max() > ae.max()


def test_summary_and_skipped_trial(tmp_path: Path) -> None:
    """export_summary.json holds every trial (NaN as null).

    A trial without an across-trial map is reported, not written.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    out = tmp_path / "out"
    _export(syn, out)  # a first export writes both trials
    assert (out / "Path1" / "trial_002.h5").exists()
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        a = f["Path1/frame_info/trial_alignment_affine"][()]
        a[..., 1] = np.nan  # MATLAB orientation: trials last
        f["Path1/frame_info/trial_alignment_affine"][...] = a
    s = _export(syn, out)
    by_trial = {q["trial"]: q for q in s["trials"]}
    assert "error" not in by_trial[1]
    assert "map" in by_trial[2]["error"]
    assert "removed" in by_trial[2]["error"]  # no stale file is left
    assert not (out / "Path1" / "trial_002.h5").exists()
    text = (out / "export_summary.json").read_text()
    assert "NaN" not in text
    j = json.loads(text)
    assert len(j["trials"]) == N_TRIALS and j["options"]["kernel"] == "exact"


def test_default_export_reconciles_trial_files(tmp_path: Path) -> None:
    """A default export removes earlier trial files it does not write and lists them.

    An export with chosen trials leaves other files alone.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    out = tmp_path / "out"
    folder = out / "Path1"
    folder.mkdir(parents=True)
    for name in ("trial_009.h5", "trial_1000.h5", "notes.txt"):
        (folder / name).write_bytes(b"old")
    s = _export(syn, out, trials=(1,))
    assert "removed" not in s
    assert (folder / "trial_009.h5").exists()
    s = _export(syn, out)
    assert s["removed"] == {"Path1": ["trial_009.h5", "trial_1000.h5"]}
    assert sorted(f.name for f in folder.iterdir()) == [
        "notes.txt",
        "trial_001.h5",
        "trial_002.h5",
    ]
    j = json.loads((out / "export_summary.json").read_text())
    assert j["removed"] == s["removed"]


def test_repeated_selectors_export_once(tmp_path: Path) -> None:
    """Repeated paths and trials give one job each.

    Two workers never write the same file.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    s = _export(syn, tmp_path / "out", paths=(1, 1), trials=(2, 2, 1), workers=2)
    assert [(q["path"], q["trial"]) for q in s["trials"]] == [(1, 1), (1, 2)]
    assert all("error" not in q for q in s["trials"])


@pytest.mark.parametrize(
    "kw",
    [
        {"trials": (0,)},
        {"trials": (-1,)},
        {"trials": (N_TRIALS + 1,)},
        {"paths": (2,)},
    ],
)
def test_selectors_outside_the_run_are_refused(
    tmp_path: Path, kw: dict[str, tuple[int, ...]]
) -> None:
    """Trials outside 1..the table's trials and paths the run does not have are refused.

    They are refused before any job starts; the CLI reports a usage error.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    with pytest.raises(ValueError, match="trials|paths"):
        _export(syn, tmp_path / "out", **kw)
    assert not (tmp_path / "out" / "Path1").exists()
    flag, values = next(iter(kw.items()))
    with pytest.raises(SystemExit) as e:
        main([
            "export-f0",
            str(syn["run"]),
            str(tmp_path / "o2"),
            "--table",
            str(syn["run"] / "trial_table.h5"),
            "--moco-dir",
            str(syn["moco"]),
            f"--{flag}",
            *[str(v) for v in values],
        ])
    assert e.value.code == 2


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    """Export a synthetic session once (default options).

    Returns
    -------
    syn : dict[str, Any]
        The synthetic session.
    out : Path
        The folder the session was exported to.
    """
    root = tmp_path_factory.mktemp("bad_options")
    syn = write_session(root / "syn", "rigid", n80=200)
    _export(syn, root / "out")
    return syn, root / "out"


@pytest.mark.parametrize(
    "kw, cli",
    [
        ({"deflate": 10}, ["--deflate", "10"]),
        ({"deflate": -1}, ["--deflate", "-1"]),
        ({"blur": -1.0}, ["--blur", "-1"]),
        ({"blur": float("nan")}, ["--blur", "nan"]),
        ({"blur": float("inf")}, ["--blur", "inf"]),
        ({"var_fac": "median"}, None),
        ({"kernel": "box"}, None),
        ({"interp": "nearest"}, None),
    ],
)
def test_invalid_options_keep_earlier_files(
    exported: tuple[dict[str, Any], Path], kw: dict[str, Any], cli: list[str] | None
) -> None:
    """An option every trial would fail on is refused before any trial.

    So a rerun with it leaves the earlier export in place; the CLI reports a
    usage error.
    """
    syn, out = exported
    files = sorted((out / "Path1").glob("trial_*.h5"))
    assert len(files) == N_TRIALS
    stamps = [f.stat().st_mtime_ns for f in files]
    with pytest.raises(ValueError):
        _export(syn, out, **kw)
    assert [f.stat().st_mtime_ns for f in files] == stamps
    if cli is None:  # argparse's choices refuse these
        return
    with pytest.raises(SystemExit) as e:
        main([
            "export-f0",
            str(syn["run"]),
            str(out),
            "--table",
            str(syn["run"] / "trial_table.h5"),
            "--moco-dir",
            str(syn["moco"]),
            *cli,
        ])
    assert e.value.code == 2
    assert [f.stat().st_mtime_ns for f in files] == stamps


def test_ignore_sources(tmp_path: Path) -> None:
    """Without sources: zero activity, no sources group, no QC."""
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    s = _export(syn, tmp_path / "out", ignore_sources=True)
    for q in s["trials"]:
        assert q["nSources"] == 0 and np.isnan(q["peakR"])
        with h5py.File(q["file"], "r") as f:
            assert not f["activity"][()].any()
            assert "sources" not in f
            assert not f["mask/footprint_support"][()].any()


def test_cli(tmp_path: Path) -> None:
    """Giant export-f0 writes the trials and returns 0."""
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    out = tmp_path / "out"
    rc = main([
        "export-f0",
        str(syn["run"]),
        str(out),
        "--table",
        str(syn["run"] / "trial_table.h5"),
        "--moco-dir",
        str(syn["moco"]),
        "--kernel",
        "matched",
        "--interp",
        "cubic",
        "--label",
        "syn",
    ])
    assert rc == 0
    with h5py.File(out / "Path1" / "trial_001.h5", "r") as f:
        assert f.attrs["label"] == "syn" and f.attrs["kernel"] == "matched"


def test_movmedian_omitnan() -> None:
    """The running median ignores NaN and shrinks at the ends."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3, 300))
    x[0, 50:60] = np.nan
    x[2, :] = np.nan
    m = f0_qc.movmedian_omitnan(x, 81)
    for i in range(2):
        for t in (0, 10, 55, 150, 299):
            w = x[i, max(0, t - 40) : t + 41]
            assert m[i, t] == pytest.approx(np.median(w[~np.isnan(w)]))
    assert np.isnan(m[2]).all()


def test_event_residual_and_peaks() -> None:
    """The event-triggered residual is 0 when the activity is the movie's signal.

    It is 1 when no activity is removed.
    """
    from scipy import sparse

    T = 400
    x = np.zeros((1, T))
    for e in (50, 150, 250, 350):
        x[0, e : e + 20] += 10 * np.exp(-np.arange(20) / 4.0)
    H = sparse.csr_matrix(np.array([[0.2], [0.5], [0.3]]))
    Y = (np.asarray(H @ x).T + 5.0).astype(np.float64)
    pk = f0_qc.peak_pixels(H)
    assert pk.tolist() == [1]
    frac, n = f0_qc.event_residual(H, x, Y, pk)
    assert n > 0 and abs(frac) < 1e-9
    frac0, _ = f0_qc.event_residual(H, x, Y + np.asarray(H @ x).T, pk)
    assert frac0 == pytest.approx(0.5)  # half of the doubled movie left
    sl, r = f0_qc.peak_fit(H, x, Y, pk)
    assert sl[0] == pytest.approx(1.0) and r[0] == pytest.approx(1.0)


def _two_channels(syn: dict[str, Any]) -> None:
    """Rewrite the synthetic movies with a second channel.

    The second channel is 2 x the first + 5, interleaved by frame; also set
    numChannels 2.
    """
    for mf in sorted(syn["moco"].glob("*_REGISTERED_DOWNSAMPLED-80Hz.h5")):
        with h5py.File(mf, "r+") as f:
            a = f["mov"][()]  # (pages, cols, rows)
            del f["mov"]
            st = np.empty((2 * a.shape[0],) + a.shape[1:], a.dtype)
            st[0::2], st[1::2] = a, 2 * a + 5
            f["mov"] = st
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        f["params/numChannels"][...] = 2


def test_written_channels_and_mean_image(tmp_path: Path) -> None:
    """The mean image follows the written channels, as movie and activity do.

    The reader indexes all three alike.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    _two_channels(syn)
    s = _export(syn, tmp_path / "c2", channels=(2,))
    with h5py.File(s["trials"][0]["file"], "r") as f:
        m, mi = f["movie"][()], f["mean_image"][()]
        valid = f["mask/valid"][()].astype(bool)
        assert m.shape[0] == 1 and mi.shape[0] == 1
        np.testing.assert_allclose(mi[0][valid], np.nanmean(m[0], 0)[valid], rtol=1e-4)
        assert int(f.attrs["activityChannel"]) == 1
    s = _export(syn, tmp_path / "c21", channels=(2, 1))
    with h5py.File(s["trials"][0]["file"], "r") as f:
        mi = f["mean_image"][()]
        np.testing.assert_allclose(mi[0], 2 * mi[1] + 5, rtol=1e-4)


def test_mean_image_over_kept_frames_and_valid_pixels(tmp_path: Path) -> None:
    """The mean image leaves out the discarded frames and is NaN outside the valid pixels.

    This is as slap2-f0 computes it at inference.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    alf = min(syn["moco"].glob("*_ALIGNMENTDATA.h5"))
    with h5py.File(alf, "r+") as f:
        rne = f["recNegErr"][()]
        rne[100:110] = 1.0  # a motion spike: those frames are discarded
        f["recNegErr"][...] = rne
    stem = alf.name.replace("_ALIGNMENTDATA.h5", "")
    mf = syn["moco"] / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5"
    with h5py.File(mf, "r+") as f:
        key = next(iter(f.keys()))
        a = f[key][()]  # (frames, cols, rows), one channel
        a[100:110] += 1000.0  # what a mean over every frame would show
        col = a.shape[1] // 2
        a[:150, col, :] = np.nan  # a column imaged in a quarter of the frames
        f[key][...] = a
    s = _export(syn, tmp_path / "out", trials=(1,))
    q = s["trials"][0]
    assert "error" not in q
    with h5py.File(q["file"], "r") as f:
        disc = f["frame/discard"][()].astype(bool)
        m, mi = f["movie"][0], f["mean_image"][0]
        valid = f["mask/valid"][()].astype(bool)
        c0 = int(np.ravel(f.attrs["cropOriginRC"])[1])
    assert disc[100:110].all()
    np.testing.assert_allclose(mi[valid], np.nanmean(m, 0)[valid], rtol=1e-4)
    assert np.nanmax(mi) < 500  # the bright discarded frames are not in it
    assert not valid[:, col - c0].any() and np.isnan(mi[:, col - c0]).all()


def test_sources_without_traces_are_refused(tmp_path: Path) -> None:
    """Sources without dF_denoised traces would give zero activity.

    The target would keep every event, so the trials are reported, not
    written.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        del f["Path1/sources/temporal/dF_denoised"]
    s = _export(syn, tmp_path / "out")
    for q in s["trials"]:
        assert "dF_denoised" in q["error"]
    assert not list((tmp_path / "out" / "Path1").glob("trial_*.h5"))


@pytest.mark.parametrize("channels", [(0,), (3,), (1, 2)])
def test_channels_outside_the_movie_are_refused(tmp_path: Path, channels: tuple[int, ...]) -> None:
    """Channels are one-based and within numChannels (1 here)."""
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    with pytest.raises(ValueError, match="channels"):
        _export(syn, tmp_path / "out", channels=channels)
    with pytest.raises(SystemExit) as e:  # the CLI reports it as a usage error
        main([
            "export-f0",
            str(syn["run"]),
            str(tmp_path / "o2"),
            "--table",
            str(syn["run"] / "trial_table.h5"),
            "--moco-dir",
            str(syn["moco"]),
            "--channels",
            *[str(c) for c in channels],
        ])
    assert e.value.code == 2


# ------------------------------------------------- activity mask, events


def _noisy_traces(syn: dict[str, Any], sd: float = 2.0) -> None:
    """Give the synthetic run noisy dF_ls (noise SD sd around dF_denoised).

    Also give it an events trace at the denoised trace's jumps.
    """
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        g = f["Path1/sources/temporal"]
        den = g["dF_denoised"][()]  # (frames, channels, sources)
        rng = np.random.default_rng(5)
        g["dF_ls"][...] = den + rng.normal(0, sd, den.shape)
        jump = np.diff(den, axis=0, prepend=den[:1])
        g["events"][...] = np.where(jump > 5, jump, 0.0)


def _plan_file(
    syn: dict[str, Any], unused: tuple[tuple[float, float], ...] = ((8.0, 40.0),)
) -> None:
    """Write a minimal SILo plan file for path 1.

    It holds the sources' seeds plus unused seeds without a source (as
    giant silo keeps it in source_extraction/silo/plan).
    """
    plan = syn["run"] / "source_extraction" / "silo" / "plan" / "path1.h5"
    plan.parent.mkdir(parents=True, exist_ok=True)
    rc = np.vstack([CENTRES, np.asarray(unused, float)])
    seeds = np.column_stack([np.ones(len(rc)), rc, np.ones(len(rc))])
    pix = np.floor(CENTRES + 0.5).astype(int)
    with h5py.File(plan, "w") as f:
        g = f.create_group("sources")
        g["seeds"] = seeds
        g["rows"] = pix[:, 0]
        g["cols"] = pix[:, 1]


def test_temporal_mask_rule() -> None:
    """A crossing masks its frames, the widening after it and the shared frames on both sides.

    Nothing else is masked.
    """
    from giant_python.export.f0_mask import MaskRule, temporal_mask

    n200 = 500
    lines200 = np.arange(n200) * 54.0
    ds = np.arange(0, n200 * 54, 134.0)
    den = np.zeros((n200, 2))
    den[200:210, 0] = 10.0  # above 2 x 1 for 10 frames
    den[300:310, 1] = 1.5  # below the threshold
    rule = MaskRule(k=2, margin_px=0, widen_tau=1, share_frames=6)
    tm = temporal_mask(den, np.ones(2), lines200, np.zeros(n200, bool), ds, rule, 30)
    assert not tm[1].any()
    f = np.flatnonzero(tm[0])
    first = int(np.argmin(np.abs(ds - 200 * 54))) - 6
    last = int(np.argmin(np.abs(ds - (209 + 30) * 54))) + 6
    assert f.min() == first and f.max() == last and f.size == last - first + 1


def test_mask_widening_uses_the_activity_channel_decay() -> None:
    """The widening's decay constant is the activity channel's, not channel 2's tau2.

    The activity channel's is SILo's tau_full, else tau_s times the
    frame rate.
    """
    from types import SimpleNamespace

    from giant_python.export.f0_training import _mask_inputs

    class Run:
        """A run with only the given params (as SiloRun.param reads them)."""

        def __init__(self, params: dict[str, object]) -> None:
            """Keep the params."""
            self.params = params

        def param(self, name: str, default: object = None) -> object:
            """Return a param, the default when missing or empty.

            Returns
            -------
            object
                The named param, or `default` if it is missing, None or an empty string.
            """
            v = self.params.get(name, default)
            return default if v is None or v == "" else v

    p = SimpleNamespace(
        sources=SimpleNamespace(n=0, rejected_rc=np.zeros((0, 2)), unused_seeds=None)
    )
    # tau_full overrides tau_s (6 frames, not 0.024 s x 200 Hz = 4.8)
    both = {
        "analyzeHz": 200.0,
        "tau_s": 0.024,
        "tau_full": 6.0,
        "tau2_s": 0.15,
        "tau2_samps": 30.0,
    }
    m = _mask_inputs(Run(both), p, {}, None)
    assert m["tau200"] == 6.0 and m["tau_seconds"] == pytest.approx(0.03)
    # tau_s in the run's frames; the recorded constant in seconds
    no_full = {"analyzeHz": 100.0, "tau_s": 0.05, "tau2_s": 0.15}
    m = _mask_inputs(Run(no_full), p, {}, None)
    assert m["tau200"] == pytest.approx(5.0)
    assert m["tau_seconds"] == pytest.approx(0.05)
    m = _mask_inputs(Run({}), p, {}, None)
    assert m["tau200"] == pytest.approx(4.8)
    assert m["tau_seconds"] == pytest.approx(0.024)


def test_activity_mask_written(tmp_path: Path) -> None:
    """mask/activity covers the sources' activity, never pixels far from a footprint.

    It also leaves quiet stretches; spots add to it; the rule and the masked
    shares are recorded.
    """
    from scipy import ndimage

    from giant_python.export.f0_mask import MaskRule

    syn = write_session(tmp_path / "syn", "rigid", n80=300)
    _noisy_traces(syn)
    _plan_file(syn)
    rule = MaskRule(k=2, margin_px=1, widen_tau=1, share_frames=6, spots="none")
    s = _export(syn, tmp_path / "m", interp="cubic", activity_mask=rule)
    s2 = _export(
        syn,
        tmp_path / "m2",
        interp="cubic",
        activity_mask=MaskRule(k=2, margin_px=1, spots="seeds"),
    )
    for q, q2 in zip(s["trials"], s2["trials"]):
        assert "error" not in q
        assert 0 < q["activityMaskFractionSupport"] < 1
        assert q["activityMaskFraction"] < q["activityMaskFractionSupport"]
        assert q2["activityMaskFraction"] >= q["activityMaskFraction"]
        with h5py.File(q["file"], "r") as f:
            am = f["mask/activity"][()].astype(bool)
            a = f["activity"][0]
            sup = f["mask/footprint_support"][()].astype(bool)
            assert f["mask/activity"].dtype == np.uint8
            assert f.attrs["activityMaskK"] == 2.0
            assert f.attrs["activityMaskSpots"] == "none"
            # SILo's tau_s default (24 ms) at 200 Hz: the activity channel's
            assert f.attrs["activityMaskTauSeconds"] == pytest.approx(0.024)
        with h5py.File(q2["file"], "r") as f:
            assert f.attrs["activityMaskWidenTau"] == 2.0  # the default
        assert am.shape == a.shape
        big = a > 0.2 * a.max()
        assert big.any() and am[big].all()  # the events are masked
        far = ~ndimage.binary_dilation(sup, iterations=3)
        assert not am[:, far].any()  # nothing beyond footprint + margin
        act = a.reshape(a.shape[0], -1).max(1) > 0
        near = ndimage.binary_dilation(act, np.ones(41, bool))
        if (~near).any():  # quiet stretches stay in the loss
            assert not am[~near][:, sup].any()


def test_mask_and_event_stats_off_by_default(tmp_path: Path) -> None:
    """Without the options neither the mask nor the statistics file."""
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    s = _export(syn, tmp_path / "out")
    with h5py.File(s["trials"][0]["file"], "r") as f:
        assert "mask/activity" not in f
    assert not (tmp_path / "out" / "event_statistics.json").exists()


def test_event_statistics(tmp_path: Path) -> None:
    """event_statistics.json: events are crossings of k noise SDs.

    SILo's small noise events in its events trace do not count; the file
    also holds rate, sizes and the synchrony against chance.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=300)
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        g = f["Path1/sources/temporal"]
        den = np.zeros(g["dF_denoised"].shape)  # (frames, channels, sources)
        T = den.shape[0]
        kern = np.exp(-np.arange(40) / 4.8)
        starts = np.arange(30, T - 60, 100)  # well apart: one event each
        for a in starts:
            den[a : a + 40, 0, :] += 40.0 * kern[: min(40, T - a)][:, None]
        rng = np.random.default_rng(3)
        g["dF_denoised"][...] = den
        g["dF_ls"][...] = den + rng.normal(0, 2.0, den.shape)
        tiny = np.zeros_like(den)
        tiny[::7] = 0.5  # SILo's small events: not activity
        g["events"][...] = tiny
    _export(syn, tmp_path / "out", event_stats=True)
    j = json.loads((tmp_path / "out" / "event_statistics.json").read_text())
    p = j["paths"][0]
    assert p["path"] == 1 and len(p["sources"]) == CENTRES.shape[0]
    assert p["thresholdSD"] == 6.0
    for src in p["sources"]:
        assert src["noise"] == pytest.approx(2.0, rel=0.15)
        assert src["events"] == starts.size
        assert src["ratePerMin"] == pytest.approx(starts.size / p["keptMinutes"])
        assert src["sizeRaw"]["q50"] == pytest.approx(40.0)
        assert src["sizeDff"]["q50"] == pytest.approx(40.0 / 50)
        assert src["ratesPerMin"]["3"] == pytest.approx(src["ratePerMin"])
    sy = p["synchrony"]
    assert 0 <= sy["observed"] <= 1 and 0 <= sy["expected"] <= 1


@pytest.mark.parametrize(
    "bad",
    [{"k": 0}, {"margin_px": -1}, {"share_frames": 1.5}, {"spots": "all"}],
)
def test_invalid_mask_rule_refused(tmp_path: Path, bad: dict[str, Any]) -> None:
    """An invalid mask rule is refused before any trial."""
    from giant_python.export.f0_mask import MaskRule

    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    with pytest.raises(ValueError, match="mask"):
        _export(syn, tmp_path / "out", activity_mask=MaskRule(**bad))


def test_cli_mask_and_event_stats(tmp_path: Path) -> None:
    """Giant export-f0 --activity-mask --event-stats writes both."""
    syn = write_session(tmp_path / "syn", "rigid", n80=300)
    _noisy_traces(syn)
    out = tmp_path / "out"
    rc = main([
        "export-f0",
        str(syn["run"]),
        str(out),
        "--table",
        str(syn["run"] / "trial_table.h5"),
        "--moco-dir",
        str(syn["moco"]),
        "--activity-mask",
        "--mask-k",
        "3",
        "--mask-spots",
        "none",
        "--event-stats",
    ])
    assert rc == 0
    with h5py.File(out / "Path1" / "trial_001.h5", "r") as f:
        assert "mask/activity" in f and f.attrs["activityMaskK"] == 3.0
    assert (out / "event_statistics.json").exists()


def test_exact_kernel_refused_when_200hz_frames_are_wider(tmp_path: Path) -> None:
    """The exact and matched kernels cannot match the movie when 200 Hz frames are wider.

    With 200 Hz frames wider than the movie's (dt200 > dt80) the trials are
    reported, not written with interpolated (too smooth) activity; the
    MATLAB exporter's kernel still exports.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        ds = f["Path1/frame_info/frame_line_idxs"]
        ds[...] = ds[()] * 3  # 200 Hz frames every ~160 lines, dt80 134
    for kernel in ("exact", "matched"):
        s = _export(syn, tmp_path / kernel, kernel=kernel)
        for q in s["trials"]:
            assert "wider than the movie's" in q["error"]
    s = _export(syn, tmp_path / "exporter", kernel="exporter")
    assert all("error" not in q for q in s["trials"])


def _trial_frames(syn: dict[str, Any]) -> np.ndarray:
    """SILo's 200 Hz frames per trial of the synthetic run.

    Returns
    -------
    np.ndarray
        Integer number of frames of each trial, from Path1/frame_info/trial_num_frames.
    """
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r") as f:
        return np.ravel(f["Path1/frame_info/trial_num_frames"][()]).astype(int)


def _set_traces(syn: dict[str, Any], den: np.ndarray, ls: np.ndarray | None = None) -> None:
    """Replace dF_denoised (and dF_ls: den + noise SD 2 unless given)."""
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        g = f["Path1/sources/temporal"]
        g["dF_denoised"][...] = den
        if ls is None:
            rng = np.random.default_rng(4)
            ls = np.nan_to_num(den) + rng.normal(0, 2.0, den.shape)
        g["dF_ls"][...] = ls


def test_event_statistics_per_trial_and_observed_time(tmp_path: Path) -> None:
    """An event across a trial boundary counts once in each trial.

    A trial without traces adds no observation time.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=300)
    n1, n2 = _trial_frames(syn)[:2]
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r") as f:
        den = np.zeros(f["Path1/sources/temporal/dF_denoised"].shape)
    den[n1 - 3 : n1 + 5, 0, :] = 40.0  # straddles the boundary
    den[20:28, 0, :] = 40.0  # one more in trial 1
    den[n1:, 0, 1] = np.nan  # source 1: trial 2 not extracted
    _set_traces(syn, den)
    _export(syn, tmp_path / "out", event_stats=True)
    p = json.loads((tmp_path / "out" / "event_statistics.json").read_text())
    s0, s1 = p["paths"][0]["sources"][:2]
    assert s0["events"] == 3  # 2 in trial 1, 1 at the start of trial 2
    assert s1["events"] == 2  # trial 2 has no trace for it
    assert s1["observedMinutes"] == pytest.approx(s0["observedMinutes"] * n1 / (n1 + n2), rel=0.02)
    assert s1["ratePerMin"] == pytest.approx(2 / s1["observedMinutes"])


def test_mask_refuses_active_sources_without_noise(tmp_path: Path) -> None:
    """A source with activity but no dF_ls (no noise estimate) would stay unmasked.

    The trial is refused.
    """
    from giant_python.export.f0_mask import MaskRule

    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r") as f:
        den = f["Path1/sources/temporal/dF_denoised"][()]
    ls = den + 0.0
    ls[:, 0, 0] = np.nan
    _set_traces(syn, den, ls)
    s = _export(syn, tmp_path / "out", activity_mask=MaskRule())
    for q in s["trials"]:
        assert "no noise estimate" in q["error"] and "[0]" in q["error"]


def test_mask_fractions_count_finite_samples(tmp_path: Path) -> None:
    """The masked shares count only finite samples of the activity channel.

    A valid pixel may miss some frames.
    """
    from giant_python.export.f0_mask import MaskRule

    syn = write_session(tmp_path / "syn", "rigid", n80=300)
    _noisy_traces(syn)
    mf = min(syn["moco"].glob("*_REGISTERED_DOWNSAMPLED-80Hz.h5"))
    with h5py.File(mf, "r+") as f:
        key = next(iter(f.keys()))
        a = f[key][()]  # (frames, cols, rows)
        a[::5, :, :] = np.where(
            np.random.default_rng(1).random(a[::5].shape) < 0.5, np.nan, a[::5]
        )  # 10% of the samples missing: every pixel stays valid
        f[key][...] = a
    s = _export(syn, tmp_path / "out", trials=(1,), activity_mask=MaskRule(k=2))
    q = s["trials"][0]
    with h5py.File(q["file"], "r") as f:
        am = f["mask/activity"][()].astype(bool)
        m = f["movie"][0]
        valid = f["mask/valid"][()].astype(bool)
    ok = np.isfinite(m) & valid[None]
    assert valid.sum() > 0 and (~np.isfinite(m[:, valid])).any()
    assert q["activityMaskFraction"] == pytest.approx(am[ok].mean())


def test_event_statistics_unavailable_and_stale_file(tmp_path: Path) -> None:
    """An active source without a noise estimate is reported as unavailable, not as zero events.

    A rerun without --event-stats removes the earlier statistics.
    """
    syn = write_session(tmp_path / "syn", "rigid", n80=300)
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r") as f:
        den = f["Path1/sources/temporal/dF_denoised"][()]
    ls = den + np.random.default_rng(2).normal(0, 2.0, den.shape)
    ls[:, 0, 0] = np.nan
    _set_traces(syn, den, ls)
    out = tmp_path / "out"
    _export(syn, out, event_stats=True)
    j = json.loads((out / "event_statistics.json").read_text())
    s0, s1 = j["paths"][0]["sources"][:2]
    assert s0["events"] is None and s0["ratePerMin"] is None
    assert "no noise estimate" in s0["unavailable"]
    assert s1["events"] > 0 and "unavailable" not in s1
    _export(syn, out)  # statistics off: the earlier file is not this run's
    assert not (out / "event_statistics.json").exists()


def test_mask_seeds_refused_without_a_map(tmp_path: Path) -> None:
    """With --mask-spots seeds, a trial whose seeds cannot be placed is refused.

    Such a trial (no across-trial map) is refused rather than written
    without them.
    """
    from giant_python.export.f0_mask import MaskRule

    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        a = f["Path1/frame_info/trial_alignment_affine"][()]
        a[..., 1] = np.nan  # trial 2 has no map
        f["Path1/frame_info/trial_alignment_affine"][...] = a
    _plan_file(syn)
    s = _export(
        syn,
        tmp_path / "out",
        ignore_sources=True,
        activity_mask=MaskRule(spots="seeds"),
    )
    by_trial = {q["trial"]: q for q in s["trials"]}
    assert "error" not in by_trial[1]
    assert "cannot be placed" in by_trial[2]["error"]
    s = _export(
        syn,
        tmp_path / "none",
        ignore_sources=True,
        activity_mask=MaskRule(spots="none"),
    )
    assert all("error" not in q for q in s["trials"])


def test_mask_seeds_refused_without_a_plan_file(tmp_path: Path) -> None:
    """Without SILo's plan file the unused seeds are unknown, not absent.

    --mask-spots seeds is refused; the default (no spots) exports.
    """
    from giant_python.export.f0_mask import MaskRule

    syn = write_session(tmp_path / "syn", "rigid", n80=200)
    s = _export(syn, tmp_path / "out", activity_mask=MaskRule(spots="seeds"))
    for q in s["trials"]:
        assert "plan file" in q["error"]
    s = _export(syn, tmp_path / "none", activity_mask=MaskRule())
    assert all("error" not in q for q in s["trials"])


def test_event_statistics_without_denoised_traces_or_f0(tmp_path: Path) -> None:
    """Without dF_denoised the path is reported as unavailable.

    Without F0 the counts and raw sizes remain and dF/F is null.
    """
    from giant_python.export.f0_events import path_statistics
    from giant_python.viewer.run import SiloRun

    syn = write_session(tmp_path / "syn", "rigid", n80=300)
    _noisy_traces(syn)
    es = syn["run"] / "source_extraction" / "experiment_summary.h5"
    with h5py.File(es, "r+") as f:
        del f["Path1/sources/temporal/F0"]
    _export(syn, tmp_path / "a", event_stats=True)
    j = json.loads((tmp_path / "a" / "event_statistics.json").read_text())
    src = j["paths"][0]["sources"][0]
    assert src["events"] > 0 and src["sizeRaw"] is not None
    assert src["sizeDff"] is None and src["f0Median"] is None
    run = SiloRun(syn["run"])
    run.traces(1).pop("dF_denoised")
    p = path_statistics(run, 1)
    assert "dF_denoised" in p["unavailable"] and p["sources"] == []


def test_synchrony_counts_only_observed_partners() -> None:
    """A partner without a trace around an event neither coincides nor counts towards chance.

    With full traces chance follows the rates.
    """
    from giant_python.export.f0_events import synchrony

    T = 1000
    a = np.array([100, 300, 500])
    b = np.array([101, 700])
    full = np.ones((2, T), bool)
    r = synchrony([([a, b], full)], 2)
    assert r["events"] == 5 and r["observed"] == pytest.approx(2 / 5)
    gap = full.copy()
    gap[1, :600] = False  # b is not observed around a's events
    b2 = b[1:]
    r2 = synchrony([([a, b2], gap)], 2)
    assert r2["events"] == 4 and r2["observed"] == 0.0
    # only b2's event has an observed partner (a, rate 3 x 5 / 1000)
    assert r2["expected"] == pytest.approx((3 * 5 / 1000) / 4, rel=1e-6)

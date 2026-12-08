"""GFP kind of the F0 training data (giant export-f0-injected).

The tests run on a synthetic recording with injected events.
"""

from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.cli import main
from giant_python.export.f0_injected import export_injected
from giant_python.export.f0_training import ExportOptions
from giant_python.io import slap2_raster
from giant_python.io.slap2_raster import RasterLayout
from giant_python.pipeline.register import register_multiroi
from giant_python.registration import multiroi
from giant_python.simulation import injection as inj

from ..registration.synthetic import (
    make_layout,
    online_offsets,
    write_recording,
)
from ..simulation.test_injection import (
    BRIGHT,
    BRIGHT_AT,
    N_CYCLES,
    registered_table,
)


@pytest.fixture(scope="module")
def copy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """Build a synthetic recording and a registered copy with injected events.

    The recording is registered as two trials; the copy gets bright injected
    events and is registered and compared (positions on the copy's grid). The
    raster layouts stay patched while the module's tests run (the synthetic
    files have no real header).

    Yields
    ------
    Path
        The copy's folder.
    """
    root = tmp_path_factory.mktemp("gfpkind")
    path = root / "rec" / "inj_DMD1-TRIAL000001.dat"
    path.parent.mkdir()
    layout = make_layout(path, n_cycles=N_CYCLES, seed=5)
    offs = online_offsets(layout.total_lines)
    write_recording(layout, seed=6, online=offs)
    path.with_name("inj_DMD1.meta").write_bytes(b"meta" * 100)
    mp = pytest.MonkeyPatch()
    mp.setattr(multiroi, "raster_layout", lambda p: layout)
    reg = root / "reg"
    reg.mkdir()
    table = registered_table(layout, reg, True, [(1, 4800), (4801, 9700)])
    out = root / "copy"
    mp.setattr(inj, "raster_layout", lambda p: layout)
    inj.inject_session(table, out, paths=(1,), settings=BRIGHT, positions=BRIGHT_AT)
    copy_layout = replace(layout, files=(str(out / "raw" / Path(layout.files[0]).name),))
    mp.setattr(multiroi, "raster_layout", lambda p: copy_layout)
    register_multiroi(
        out / "trial_table.h5",
        {"maxshift": 6, "compensate_online": True},
        execution={"device": "cpu", "max_workers": 1},
    )
    assert inj.main(["compare", str(out)]) == 0
    # f0_injected reads the original's layout and replaces its files
    mp.setattr(slap2_raster, "raster_layout", lambda p: layout)
    yield out
    mp.undo()


def test_activity_is_the_injected_photons(copy: Path, tmp_path: Path) -> None:
    """The activity holds the injected photons as drawn.

    Their sum matches the noiseless expectation within Poisson noise, nothing
    is injected far from the sources, and the file has the training layout.
    """
    s = export_injected(copy, tmp_path / "out", ExportOptions(label="syn"), expected=True)
    assert [q["trial"] for q in s["trials"]] == [1, 2]
    truth = inj.read_truth(copy / inj.TRUTH_NAME)["paths"][1]
    for q in s["trials"]:
        assert "error" not in q, q
        assert q["kind"] == "gfp_injected" and q["nSources"] == 3
        assert q["drawnOverExpected"] == pytest.approx(1.0, abs=0.05)
        with h5py.File(q["file"], "r") as f:
            a, m = f["activity"][0], f["movie"][0]
            e = f["activity_expected"][0]
            sup = f["mask/footprint_support"][()].astype(bool)
            r0, c0 = (int(v) for v in np.ravel(f.attrs["cropOriginRC"]))
            assert a.shape == m.shape and e.shape == a.shape
            assert f.attrs["kind"] == "gfp_injected"
            assert int(f.attrs["originalTrial"]) == q["trial"]
            assert f.attrs["registrationStem"] == q["registrationStem"]
            assert f"DMD{q['path']}" in q["registrationStem"]
            pr, pc = f["sources/peak_row"][()], f["sources/peak_col"][()]
        pos = truth["trials_detail"][q["trial"]]["positions_copy_rc"]
        np.testing.assert_array_equal(pr, np.rint(pos[:, 0]).astype(int) - r0)
        np.testing.assert_array_equal(pc, np.rint(pos[:, 1]).astype(int) - c0)
        assert sup.any() and np.abs(a[:, ~sup]).max() < 1e-2 * a.max()
        assert e[:, sup].sum() > 0 and a[:, sup].sum() == pytest.approx(e[:, sup].sum(), rel=0.05)


def test_cli_and_selection(copy: Path, tmp_path: Path) -> None:
    """Giant export-f0-injected writes the chosen trial.

    Trials the copy does not have are refused.
    """
    out = tmp_path / "out"
    rc = main(["export-f0-injected", str(copy), str(out), "--trials", "2"])
    assert rc == 0
    assert (out / "Path1" / "trial_002.h5").exists()
    assert not (out / "Path1" / "trial_001.h5").exists()
    with pytest.raises(SystemExit) as e:
        main(["export-f0-injected", str(copy), str(out), "--trials", "3"])
    assert e.value.code == 2


def test_target_is_the_original_on_the_copys_grid(copy: Path, tmp_path: Path) -> None:
    """Movie - activity equals the original's samples on the copy's grid.

    The samples are formed with the copy's registration (its kernel and
    resampling weights): the injected events leave nothing in the target.
    """
    from giant_python.export.f0_injected import kernel_lines
    from giant_python.io.slap2_raster import read_raster_samples
    from giant_python.simulation.render import iter_registered_frames

    s = export_injected(copy, tmp_path / "out", ExportOptions(trials=(1,)))
    q = s["trials"][0]
    truth = inj.read_truth(copy / inj.TRUTH_NAME)
    layout = slap2_raster.raster_layout("unused")  # the patched layout
    al = inj.read_alignment(copy / "motion_correction" / "E1T1DMD1_ALIGNMENTDATA.h5")
    with h5py.File(q["file"], "r") as f:
        m, a = f["movie"][0], f["activity"][0]
        r0, c0 = (int(v) for v in np.ravel(f.attrs["cropOriginRC"]))
        dt = float(f.attrs["movieDtLines"])
        disc = f["frame/discard"][()].astype(bool)
    assert dt == kernel_lines(layout, 80.0)
    orig = read_raster_samples(layout, (0, layout.num_cycles))[:1].astype(np.float32)
    times = np.asarray(al.ds_frames, np.int64)[: m.shape[0]]
    ref = np.full((times.size,) + al.shape, np.nan, np.float32)
    for idx, frames, _ in iter_registered_frames(layout, orig, 0, al, times, int(dt)):
        ref[idx] = frames[0].numpy()
    R, C = m.shape[1:]
    ref = ref[:, r0 : r0 + R, c0 : c0 + C]
    ok = np.isfinite(m) & np.isfinite(ref) & ~disc[:, None, None]
    assert ok.mean() > 0.5
    np.testing.assert_allclose((m - a)[ok], ref[ok], atol=1e-2 * np.nanmax(a))
    assert truth["paths"][1]["events"]["source"].size > 0


@pytest.mark.parametrize("channels", [(0,), (3,)])
def test_channels_outside_the_movie_are_refused(
    copy: Path, tmp_path: Path, channels: tuple[int, ...]
) -> None:
    """Channels are one-based and within the alignment file's numChannels."""
    with pytest.raises(ValueError, match="channels"):
        export_injected(copy, tmp_path / "out", ExportOptions(channels=channels))


def test_footprints_rebuilt_from_the_truth() -> None:
    """Gaussian footprints come back with their recorded widths and radius.

    An image footprint is refused when its model is needed.
    """
    from giant_python.export.f0_injected import injected_footprints

    g = {"kind": "gaussian", "sigma_rc": [1.0, 2.0], "radius_px": 8.0}
    fp = injected_footprints({"footprint": {"params": [g]}}, True)[0]
    assert fp.sigma == (1.0, 2.0) and fp.radius == pytest.approx(8.0)
    img = {"kind": "image", "center_rc": [1.0, 1.0], "radius_px": 3.0}
    assert injected_footprints({"footprint": {"params": [img]}}, False) == [None]
    with pytest.raises(ValueError, match="image"):
        injected_footprints({"footprint": {"params": [img]}}, True)


def test_default_export_reconciles_and_selection_keeps(copy: Path, tmp_path: Path) -> None:
    """A default export removes earlier trial files it does not write.

    An export of chosen trials leaves them.
    """
    out = tmp_path / "out"
    (out / "Path1").mkdir(parents=True)
    (out / "Path1" / "trial_007.h5").write_bytes(b"old")
    s = export_injected(copy, out, ExportOptions(trials=(2,)))
    assert "removed" not in s and (out / "Path1" / "trial_007.h5").exists()
    s = export_injected(copy, out)
    assert s["removed"] == {"Path1": ["trial_007.h5"]}
    assert sorted(f.name for f in (out / "Path1").iterdir()) == [
        "trial_001.h5",
        "trial_002.h5",
    ]


def test_ragged_copy_and_bounded_reads(
    copy: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A column without a recording on the path is skipped (no error).

    A trial reads only the cycles its frames' kernels reach.
    """
    import giant_python.export.f0_injected as fi

    real = inj.read_truth

    def ragged(path: str | Path) -> dict:
        """Read the truth without trial 1 on path 1.

        Returns
        -------
        dict
            The truth, with trial 1 removed from path 1's trials_detail.
        """
        t = real(path)
        t["paths"][1]["trials_detail"].pop(1)  # trial 1 not on this path
        return t

    monkeypatch.setattr(inj, "read_truth", ragged)
    ranges = []
    real_read = slap2_raster.read_raster_samples

    def spy(layout: RasterLayout, cycles: tuple[int, int], *a: object, **k: object) -> np.ndarray:
        """Record the cycles read.

        Returns
        -------
        np.ndarray
            The samples from the real read_raster_samples.
        """
        ranges.append(tuple(cycles))
        return real_read(layout, cycles, *a, **k)

    monkeypatch.setattr(slap2_raster, "read_raster_samples", spy)
    s = fi.export_injected(copy, tmp_path / "out")
    assert [q["trial"] for q in s["trials"]] == [2]
    assert "error" not in s["trials"][0]
    layout = slap2_raster.raster_layout("unused")
    assert ranges and all(c0 > 0 for c0, _ in ranges)  # trial 2 starts later
    assert all(c1 - c0 < layout.num_cycles for c0, c1 in ranges)


def test_peaks_of_an_empty_source_list() -> None:
    """A copy without placed sources has no peaks (no index error)."""
    from giant_python.export.f0_injected import peak_positions

    pth = {
        "peak_pixel_rc": np.zeros((0, 2)),
        "positions_rc": np.zeros((0, 2)),
        "footprint": {"params": []},
    }
    assert peak_positions(pth, np.zeros((0, 2))).shape == (0, 2)


def test_moved_copy_duplicate_channels_and_stale_paths(copy: Path, tmp_path: Path) -> None:
    """A copy moved to another folder exports from its own raw files.

    A repeated injected channel gets the activity in every occurrence; a full
    export clears trial files of paths the copy does not have.
    """
    import shutil

    moved = tmp_path / "moved"
    shutil.copytree(copy, moved)
    out = tmp_path / "out"
    (out / "Path2").mkdir(parents=True)
    (out / "Path2" / "trial_001.h5").write_bytes(b"old")
    s = export_injected(moved, out, ExportOptions(channels=(1, 1)))
    assert all("error" not in q for q in s["trials"])
    assert s["removed"]["Path2"] == ["trial_001.h5"]
    with h5py.File(s["trials"][0]["file"], "r") as f:
        a = f["activity"][()]
    assert a.shape[0] == 2 and np.array_equal(a[0], a[1]) and a[0].max() > 0

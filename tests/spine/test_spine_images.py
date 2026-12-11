"""Tests of the per-trial F0 images (:mod:`giant_python.spine.images`)."""

import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.spine.images import (
    baseline_trial_mean,
    file_identity,
    kept_frames,
    network_f0_stack,
    stack_key,
    to_consensus,
)
from giant_python.spine.summary_io import TrialMap

from . import synthetic as syn


def test_kept_frames_trims_both_ends() -> None:
    """The first and last round(trim_s * align_hz) frames are left out."""
    keep = kept_frames(np.zeros(100), align_hz=10.0, trim_s=0.5)
    assert not keep[:5].any() and not keep[-5:].any()
    assert keep[5:95].all()


def test_kept_frames_falls_back_when_too_short() -> None:
    """A trial too short to trim keeps its frames that are not discarded."""
    keep = kept_frames(np.zeros(10), align_hz=10.0, trim_s=1.0)
    assert keep.all()


def test_kept_frames_drops_motion_discards() -> None:
    """Frames SiLo discards for motion do not enter."""
    rne = np.zeros(400)
    rne[200:204] = 1.0  # a sharp rise of the registration error
    keep = kept_frames(rne, align_hz=80.0, trim_s=0.0)
    assert not keep[200:204].any()
    assert keep[:150].all()


def _baseline_file(path: Path, frames: np.ndarray) -> None:
    """Write frames (frame, rows, cols) as a baseline file."""
    with h5py.File(path, "w") as f:
        f["baseline"] = np.transpose(frames, (0, 2, 1)).astype(np.float32)


def test_baseline_trial_mean_matches_numpy(tmp_path: Path) -> None:
    """The blockwise mean over kept frames equals numpy's, NaN kept out."""
    rng = np.random.default_rng(1)
    frames = rng.random((70, 6, 9))
    frames[:, 0, 0] = np.nan  # an invalid pixel
    path = tmp_path / "b.h5"
    _baseline_file(path, frames)
    keep = np.ones(70, bool)
    keep[::3] = False
    mean, n = baseline_trial_mean(path, keep, chunk=8)
    assert n == keep.sum()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the NaN pixel
        expect = np.nanmean(frames[keep], axis=0)
    np.testing.assert_allclose(mean[1:, 1:], expect[1:, 1:], rtol=1e-6)
    assert np.isnan(mean[0, 0])


def test_baseline_trial_mean_same_for_any_storage_chunks(tmp_path: Path) -> None:
    """Reading whole storage chunks gives the mean of the blockwise read of an unchunked file.

    The mean is the same to the bit (storage chunks that are, and are
    not, a multiple of the block).
    """
    rng = np.random.default_rng(2)
    frames = (10 * rng.random((300, 5, 7))).astype(np.float16)
    frames[40:60, 1, 1] = np.nan
    keep = rng.random(300) > 0.3
    keep[64:128] = False  # a block without kept frames
    means = []
    for depth in (None, 256, 100, 16):
        path = tmp_path / f"b{depth}.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset(
                "baseline",
                data=np.transpose(frames, (0, 2, 1)),
                chunks=None if depth is None else (depth, 4, 3),
                compression=None if depth is None else "gzip",
            )
        mean, n = baseline_trial_mean(path, keep)
        assert n == keep.sum()
        means.append(mean)
    for mean in means[1:]:
        np.testing.assert_array_equal(mean, means[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        expect = np.nanmean(frames[keep].astype(np.float64), axis=0)
    np.testing.assert_allclose(means[0], expect, rtol=1e-12)


def test_baseline_trial_mean_reads_whole_storage_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every read starts and ends on a storage-chunk boundary.

    This is also so where the chunks are not a multiple of the block that is
    summed: no compressed chunk is read twice.
    """
    frames = np.ones((300, 5, 7), np.float16)
    keep = np.ones(300, bool)
    real = h5py.Dataset.__getitem__
    for depth in (256, 100, 16):
        path = tmp_path / f"b{depth}.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset(
                "baseline",
                data=np.transpose(frames, (0, 2, 1)),
                chunks=(depth, 4, 3),
                compression="gzip",
            )
        reads = []

        def spy(ds: h5py.Dataset, key: object) -> object:
            """Record the frame ranges read from the dataset.

            Returns
            -------
            object
                What the real read of key from the dataset returns.
            """
            if isinstance(key, slice):
                reads.append((key.start, key.stop))
            return real(ds, key)

        monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
        baseline_trial_mean(path, keep)
        monkeypatch.setattr(h5py.Dataset, "__getitem__", real)
        assert reads and reads[0][0] == 0 and reads[-1][1] == 300
        for (a, b), (a2, _) in zip(reads, reads[1:] + [(300, None)]):
            assert a % depth == 0 and b == a2


def test_baseline_trial_mean_checks_frame_count(tmp_path: Path) -> None:
    """A frame mask of the wrong length is refused."""
    path = tmp_path / "b.h5"
    _baseline_file(path, np.ones((10, 3, 3)))
    with pytest.raises(ValueError, match="frame flags"):
        baseline_trial_mean(path, np.ones(9, bool))


def test_to_consensus_undoes_a_shift() -> None:
    """A shifted trial image lands back on the consensus scene."""
    tmap = TrialMap(np.array([[[1, 0, 0], [0, 1, 0]], [[1, 0, 2], [0, 1, -1]]], float))
    scene = syn.scene(1)
    trial = np.full_like(scene, np.nan)
    trial[2:, :-1] = scene[:-2, 1:]  # trial pixel = consensus pixel + (2, -1)
    out = to_consensus(trial, tmap, 1, scene.shape)
    ok = np.isfinite(out)
    assert ok.sum() > 0.8 * ok.size
    np.testing.assert_allclose(out[ok], scene[ok])


def test_to_consensus_places_small_trials_top_left() -> None:
    """A trial smaller than the frame is padded at the bottom right."""
    tmap = TrialMap(np.array([[[1, 0, 0], [0, 1, 0]]], float))
    img = np.arange(12.0).reshape(3, 4)
    out = to_consensus(img, tmap, 0, (5, 6))
    np.testing.assert_array_equal(out[:3, :4], img)
    assert np.isnan(out[3:]).all() and np.isnan(out[:, 4:]).all()


def test_network_f0_stack_recovers_the_scene(tmp_path: Path) -> None:
    """Per-trial F0 images equal the scaled scene where the trial covers it.

    The trimmed frames do not enter.
    """
    s = syn.make_session(tmp_path)
    tmap = TrialMap(np.stack([[[1, 0, dr], [0, 1, dc]] for dr, dc in syn.SHIFTS]).astype(float))
    stems = [f"E1T{t + 1}DMD1" for t in range(syn.N_TRIALS)]
    st = network_f0_stack(s["baselines"], s["moco"], stems, tmap, (syn.H, syn.W), trim_s=0.1)
    assert st.images.shape == (syn.N_TRIALS, syn.H, syn.W)
    assert (st.n_frames == syn.N_FRAMES - 16).all()
    for t in range(syn.N_TRIALS):
        expect = syn.consensus_trial(1, t)
        ok = np.isfinite(st.images[t]) & np.isfinite(expect)
        assert ok.sum() > 0.7 * ok.size
        # float16 storage of the baseline
        np.testing.assert_allclose(st.images[t][ok], expect[ok], rtol=1e-3)
    assert st.attrs["checkpoint"] == "synthetic.pt"
    assert st.inputs[0]["baseline"]["name"] == "E1T1DMD1_BASELINE-80Hz.h5"


def test_network_f0_stack_skips_missing_trials(tmp_path: Path) -> None:
    """Trials without a stem, a baseline file or a map stay NaN."""
    s = syn.make_session(tmp_path)
    affine = np.zeros((syn.N_TRIALS, 2, 3))
    affine[:, :, :2] = np.eye(2)
    affine[2] = np.nan  # trial 3 not aligned
    stems = ["E1T1DMD1", None, "E1T3DMD1", "missing"]
    st = network_f0_stack(s["baselines"], s["moco"], stems, TrialMap(affine), (syn.H, syn.W))
    assert np.isfinite(st.images[0]).any()
    assert all(np.isnan(st.images[t]).all() for t in (1, 2, 3))
    assert list(st.n_frames[1:]) == [0, 0, 0]


def test_stack_key_changes_with_inputs() -> None:
    """The cache key depends on every part."""
    a = stack_key("x", {"trim_s": 1.0}, np.zeros(3))
    assert a == stack_key("x", {"trim_s": 1.0}, np.zeros(3))
    assert a != stack_key("x", {"trim_s": 0.5}, np.zeros(3))
    assert a != stack_key("x", {"trim_s": 1.0}, np.ones(3))


def test_file_identity_keeps_folders_apart(tmp_path: Path) -> None:
    """Two files with the same name, size and modification time have different identities.

    This is so when they are in different folders.
    """
    import os

    a = tmp_path / "a" / "x.h5"
    b = tmp_path / "b" / "x.h5"
    for f in (a, b):
        f.parent.mkdir()
        f.write_bytes(b"same")
        os.utime(f, ns=(10**18, 10**18))
    ia, ib = file_identity(a), file_identity(b)
    assert {k: ia[k] for k in ("name", "size", "mtime_ns")} == {
        k: ib[k] for k in ("name", "size", "mtime_ns")
    }
    assert ia != ib


def test_network_f0_stack_reads_the_aligned_flags_once(tmp_path: Path) -> None:
    """The aligned flags are read once, not per trial.

    The flags are a scan of every trial's map.
    """
    s = syn.make_session(tmp_path)
    calls = []

    class CountingMap(TrialMap):
        """A trial map that counts reads of its aligned flags."""

        @property
        def aligned(self) -> np.ndarray:
            """The flags, counting the read.

            Returns
            -------
            np.ndarray
                Which trials have a map (bool per trial).
            """
            calls.append(1)
            return TrialMap.aligned.fget(self)

    affine = np.zeros((syn.N_TRIALS, 2, 3))
    affine[:, :, :2] = np.eye(2)
    stems = [f"E1T{t + 1}DMD1" for t in range(syn.N_TRIALS)]
    network_f0_stack(s["baselines"], s["moco"], stems, CountingMap(affine), (syn.H, syn.W))
    assert len(calls) == 1


def test_trim_dropped_flags_untrimmed_trials() -> None:
    """trim_dropped says whether kept_frames had to drop the trim."""
    from giant_python.spine.images import trim_dropped

    rne = np.zeros(20)
    keep = kept_frames(rne, 10.0, trim_s=0.3)
    assert not trim_dropped(keep, 3)
    keep = kept_frames(rne, 10.0, trim_s=1.0)  # 10 + 10 frames: nothing left
    assert keep.all() and trim_dropped(keep, 10)
    assert not trim_dropped(keep, 0)


def test_network_f0_stack_is_the_same_with_a_pool(tmp_path: Path) -> None:
    """Trials averaged by a pool's workers give the stack made here.

    The workers are threads here; the readout uses processes. The stack is the
    same bit for bit, in order, with the progress of every trial.
    """
    from concurrent.futures import ThreadPoolExecutor

    from giant_python.spine.parallel import LazyPool

    s = syn.make_session(tmp_path)
    affine = np.zeros((syn.N_TRIALS, 2, 3))
    affine[:, :, :2] = np.eye(2)
    affine[:, 0, 2] = [dr for dr, _ in syn.SHIFTS]
    affine[:, 1, 2] = [dc for _, dc in syn.SHIFTS]
    stems = [f"E1T{t + 1}DMD1" for t in range(syn.N_TRIALS)]
    stems[1] = None
    args = (s["baselines"], s["moco"], stems, TrialMap(affine))
    ref = network_f0_stack(*args, (syn.H, syn.W), trim_s=0.1)
    seen = []
    with ThreadPoolExecutor(3) as pool:
        got = network_f0_stack(
            *args,
            (syn.H, syn.W),
            trim_s=0.1,
            pool=pool,
            progress=lambda t, n, stem: seen.append(t),
        )
    one = network_f0_stack(*args, (syn.H, syn.W), trim_s=0.1, pool=LazyPool(1))
    for st in (got, one):
        assert st.images.tobytes() == ref.images.tobytes()
        np.testing.assert_array_equal(st.n_frames, ref.n_frames)
        np.testing.assert_array_equal(st.untrimmed, ref.untrimmed)
        assert st.inputs == ref.inputs and st.attrs == ref.attrs
    assert seen == list(range(syn.N_TRIALS))


def _stack_args(s: dict, missing: int | None = 1) -> tuple[Path | str, Path | str, list, TrialMap]:
    """Return network_f0_stack's first arguments for the synthetic session s.

    The path is 1, and trial missing is without a stem.

    Returns
    -------
    tuple[Path | str, Path | str, list, TrialMap]
        The baseline folder, the motion-correction folder, the trial stems and
        the trial maps.
    """
    affine = np.zeros((syn.N_TRIALS, 2, 3))
    affine[:, :, :2] = np.eye(2)
    affine[:, 0, 2] = [dr for dr, _ in syn.SHIFTS]
    affine[:, 1, 2] = [dc for _, dc in syn.SHIFTS]
    stems = [f"E1T{t + 1}DMD1" for t in range(syn.N_TRIALS)]
    if missing is not None:
        stems[missing] = None
    return s["baselines"], s["moco"], stems, TrialMap(affine)


@pytest.mark.parametrize("one", ["none", "lazy"])
def test_network_f0_stack_reports_each_trial_before_its_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one: str
) -> None:
    """Without workers each trial is reported before its files are read.

    This is as before the workers; the trials left out too, in order.
    """
    from giant_python.spine import images
    from giant_python.spine.parallel import LazyPool

    s = syn.make_session(tmp_path)
    events = []
    read = images.read_rec_neg_err

    def reading(path: str | Path) -> np.ndarray:
        """Record the trial whose alignment file is read.

        Returns
        -------
        np.ndarray
            The recNegErr of the alignment file.
        """
        events.append(("read", int(Path(path).name[3])))
        return read(path)

    monkeypatch.setattr(images, "read_rec_neg_err", reading)
    network_f0_stack(
        *_stack_args(s),
        (syn.H, syn.W),
        trim_s=0.1,
        progress=lambda t, n, stem: events.append(("start", t + 1)),
        pool=None if one == "none" else LazyPool(1),
    )
    want = []
    for t in range(1, syn.N_TRIALS + 1):
        want += [("start", t)] + ([("read", t)] if t != 2 else [])
    assert events == want


@pytest.mark.parametrize("one", ["none", "lazy"])
def test_a_failing_first_trial_is_reported_and_stops_the_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, one: str
) -> None:
    """A trial whose alignment file cannot be read has been reported.

    Its error surfaces before the next trial is read.
    """
    from giant_python.spine import images
    from giant_python.spine.parallel import LazyPool

    s = syn.make_session(tmp_path)
    (Path(s["moco"]) / "E1T1DMD1_ALIGNMENTDATA.h5").write_bytes(b"not hdf5")
    reads, seen = [], []
    read = images.read_rec_neg_err

    def reading(path: str | Path) -> np.ndarray:
        """Record the alignment files read.

        Returns
        -------
        np.ndarray
            The recNegErr of the alignment file.
        """
        reads.append(Path(path).name)
        return read(path)

    monkeypatch.setattr(images, "read_rec_neg_err", reading)
    with pytest.raises(OSError):
        network_f0_stack(
            *_stack_args(s),
            (syn.H, syn.W),
            trim_s=0.1,
            progress=lambda t, n, stem: seen.append(t),
            pool=None if one == "none" else LazyPool(1),
        )
    assert seen == [0] and reads == ["E1T1DMD1_ALIGNMENTDATA.h5"]


def test_to_consensus_checks_the_image_first() -> None:
    """An unusable image is reported before an unusable map.

    This is as before the grid positions were computed apart.
    """
    with pytest.raises(AttributeError, match="shape"):
        to_consensus(None, None, 0, (4, 4))


@pytest.mark.processes
def test_workers_read_the_files_of_the_callers_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative folders mean the caller's current folder to the workers.

    This is so even when their pool was started from another folder.
    """
    import os

    from giant_python.spine.parallel import LazyPool

    s = syn.make_session(tmp_path / "b")
    (tmp_path / "a").mkdir()
    ref = network_f0_stack(*_stack_args(s), (syn.H, syn.W), trim_s=0.1)
    monkeypatch.chdir(tmp_path / "a")
    pool = LazyPool(2)
    try:
        assert pool.submit(os.getcwd).result() == str(tmp_path / "a")
        monkeypatch.chdir(tmp_path / "b")
        rel = {k: os.path.relpath(s[k]) for k in ("baselines", "moco")}
        got = network_f0_stack(
            *_stack_args(dict(s, **rel)),
            (syn.H, syn.W),
            trim_s=0.1,
            pool=pool,
        )
    finally:
        pool.shutdown()
    assert got.images.tobytes() == ref.images.tobytes()
    assert got.inputs == ref.inputs and got.attrs == ref.attrs

"""Depth of registered frames in the reference stack (registration.depth)."""

import json
import os
import weakref
from pathlib import Path
from types import ModuleType

import h5py
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter, map_coordinates

from giant_python.io.hdf5 import save_struct_h5, write_matlab_value
from giant_python.registration import depth, focus

HZ = 80.0
SHAPE = (80, 64)  # rows, cols of the registered frames
ORIGIN = (33.4, 27.7)  # where they lie in the stack (rows, cols)
Z = 10.0 + np.arange(15.0)  # planes, um


def _tissue(seed: int = 0) -> np.ndarray:
    """Return a two-channel volume with structure of about 2 um in depth.

    Returns
    -------
    np.ndarray
        (channels, planes, rows, cols), expected photons (about 2 to 40).
    """
    rng = np.random.default_rng(seed)
    out = []
    for scale in (1.0, 0.6):
        v = gaussian_filter(rng.random((Z.size, 150, 130)), (2.0, 1.8, 1.8), mode="nearest")
        v = (v - v.min()) / np.ptp(v)
        out.append(scale * (2.0 + 60.0 * v**3))
    return np.stack(out)


VOLUME = _tissue()
STACK = depth.make_stack(np.round(100 * VOLUME).astype(np.int16), Z, (1, 2))


def _frames(z: np.ndarray, gain: np.ndarray | float = 1.0, seed: int = 1) -> np.ndarray:
    """Photon counts of the tissue at a depth per frame.

    Parameters
    ----------
    z : ndarray
        Depth of each frame (um).
    gain : ndarray or float
        Brightness relative to the volume: per frame, or per pixel (rows, cols).
    seed : int
        Seed of the noise.

    Returns
    -------
    np.ndarray
        (frames, channels, cols, rows) float32, as pages are stored.
    """
    rng = np.random.default_rng(seed)
    r, c = np.meshgrid(*(o + np.arange(n) for o, n in zip(ORIGIN, SHAPE)), indexing="ij")
    levels, which = np.unique(np.round(z, 2), return_inverse=True)
    gain = np.asarray(gain, float)
    out = np.zeros((z.size, 2, *SHAPE), np.float32)
    for ch in range(2):
        rate = np.stack([
            map_coordinates(VOLUME[ch], [np.full(SHAPE, v - Z[0]), r, c], order=1, mode="nearest")
            for v in levels
        ])[which]
        out[:, ch] = rng.poisson(rate * (gain[:, None, None] if gain.ndim == 1 else gain))
    out[:, :, :3] = np.nan  # an unimaged edge
    return out.swapaxes(2, 3)


def _depths(n: int = 1600) -> tuple[np.ndarray, np.ndarray]:
    """Return a slow drift of 1 um with brief shifts of up to 2 um on it.

    Returns
    -------
    z, shift : np.ndarray
        Depth of each frame (um) and its part due to the brief shifts.
    """
    shift = np.zeros(n)
    for i, dz in enumerate((-2.0, -1.0, -0.5, 0.5, 1.0, 2.0) * 4):
        a = 40 + 64 * i
        shift[a : a + 6] = dz
    return 16.5 + np.linspace(0, 1, n) + shift, shift


def test_depths_follow_shifts_and_drift() -> None:
    """Brief shifts and slow drift are found in micrometers, brightness is not mistaken for them."""
    z, shift = _depths()
    gain = np.ones(z.size)
    gain[700:706] = 0.7  # a dimmer frame is not deeper
    movie = _frames(z, gain)
    movie[1300] = np.nan
    d = depth.stack_depth(movie, 2, HZ, STACK, (30.0, 30.0))
    assert d.channels == (1, 2)
    np.testing.assert_allclose([d.placement.row, d.placement.col], ORIGIN, atol=0.1)
    assert d.placement.corr > 0.9
    np.testing.assert_array_equal(d.chunk_start, [0, 800])
    assert np.isnan(d.z[1300]) and np.isfinite(np.delete(d.z, 1300)).all()
    err = d.z - z
    quiet = (shift == 0) & np.isfinite(err)
    assert abs(np.mean(err[quiet])) < 0.1
    assert np.std(err[quiet]) < 0.12
    for dz in np.unique(shift[shift != 0]):
        assert abs(np.mean(err[shift == dz])) < 0.1 * abs(dz) + 0.06
    assert abs(np.mean(err[700:706])) < 0.1
    np.testing.assert_allclose(d.chunk_z, [z[:800].mean(), z[800:].mean()], atol=0.1)
    # the standard error is that of the frames' noise
    noise = np.nanstd(np.diff(d.z_fast[quiet])) / np.sqrt(2)
    assert 0.6 < np.nanmedian(d.z_sd) / noise < 1.5


def test_tissue_unlike_the_stack_keeps_the_scale_of_shifts() -> None:
    """Brightness that changed since the stack was made does not change the measured shifts."""
    rng = np.random.default_rng(5)
    change = np.exp(gaussian_filter(rng.standard_normal(SHAPE), 2.0) * 3.0)
    assert np.std(np.log(change)) > 0.3
    z, shift = _depths()
    d = depth.stack_depth(_frames(z, change), 2, HZ, STACK, ORIGIN)
    err = d.z - z
    fast = shift != 0
    assert abs(np.polyfit(shift[fast], d.z_fast[fast], 1)[0] - 1) < 0.15
    assert np.std(err) < 0.2


def test_frames_near_the_end_of_the_stack() -> None:
    """Depths stay within the stack; frames whose best depth is at its end get none."""
    z = np.full(800, Z[-1] - 0.6)
    z[100:110] = Z[-1] - 3.0
    d = depth.stack_depth(_frames(z), 2, HZ, STACK, ORIGIN)
    assert np.nanmax(d.z) <= Z[-1]
    np.testing.assert_allclose(np.nanmean(d.z[100:110]), Z[-1] - 3.0, atol=0.4)
    beyond = np.full(800, Z[-1] + 2.0)  # the volume repeats its last plane
    assert depth.stack_depth(_frames(beyond), 2, HZ, STACK, ORIGIN).chunk_z[0] == Z[-1]


def test_a_stack_with_one_of_the_movies_channels() -> None:
    """The movie's channel of the stack's number is used; without any the estimate is refused."""
    z, shift = _depths(800)
    movie = _frames(z)
    one = depth.make_stack(STACK.images[1:], Z, (2,))
    d = depth.stack_depth(movie, 2, HZ, one, ORIGIN)
    assert d.channels == (2,)
    assert np.std((d.z - z)[shift == 0]) < 0.25
    with pytest.raises(ValueError, match="no channel"):
        depth.stack_depth(movie, 2, HZ, depth.make_stack(STACK.images[:1], Z, (3,)), ORIGIN)
    with pytest.raises(ValueError, match="too few pixels"):
        depth.stack_depth(np.full_like(movie, np.nan), 2, HZ, STACK, ORIGIN)


@pytest.mark.parametrize("level", [0.0, 3.0])
def test_a_channel_without_structure_is_left_out(level: float) -> None:
    """A dark or flat channel leaves the other's depths and placement as they are alone."""
    movie = _frames(_depths(400)[0])
    one = depth.make_stack(STACK.images[:1], Z, (1,))
    alone = depth.stack_depth(movie, 2, HZ, one, (31.0, 30.0))
    flat = movie.copy()
    flat[:, 1] = np.where(np.isfinite(movie[:, 1]), level, np.nan)
    d = depth.stack_depth(flat, 2, HZ, STACK, (31.0, 30.0))
    np.testing.assert_allclose([d.placement.row, d.placement.col], ORIGIN, atol=0.1)
    np.testing.assert_allclose(d.placement.corr, alone.placement.corr, atol=1e-3)
    np.testing.assert_allclose(d.chunk_z, alone.chunk_z, atol=0.01)
    np.testing.assert_allclose(d.z, alone.z, atol=0.05)
    flat[:, 0] = flat[:, 1]
    with pytest.raises(ValueError, match="no structure"):
        depth.stack_depth(flat, 2, HZ, STACK, ORIGIN)


def test_unrelated_tissue_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    """A trial that is not in the stack gets a warning."""
    other = depth.make_stack(_tissue(9), Z, (1, 2))
    d = depth.stack_depth(_frames(np.full(200, 17.0)), 2, HZ, other, ORIGIN)
    assert d.placement.corr < depth.LOW_CORRELATION
    assert "doubtful" in caplog.text


def test_make_stack_sorts_planes_and_refuses_unusable_ones() -> None:
    """Planes come in ascending depth; few or uneven ones are an error."""
    back = depth.make_stack(STACK.images[:, ::-1], Z[::-1], (1, 2))
    np.testing.assert_array_equal(back.images, STACK.images)
    assert back.digest == STACK.digest
    assert depth.make_stack(STACK.images, Z + 1, (1, 2)).digest != STACK.digest
    wide = STACK.images.reshape(*STACK.images.shape[:2], 130, 150)  # the same bytes
    assert depth.make_stack(wide, Z, (1, 2)).digest != STACK.digest
    with pytest.raises(ValueError, match="planes"):
        depth.make_stack(STACK.images[:, :4], Z[:4], (1, 2))
    with pytest.raises(ValueError, match="evenly"):
        depth.make_stack(STACK.images, Z**2, (1, 2))
    with pytest.raises(ValueError, match="spans 1.4 um"):
        depth.make_stack(STACK.images, Z / 10, (1, 2))


def test_planes_of_slightly_uneven_spacing_are_used_at_their_own_depth() -> None:
    """Interpolating planes that vary linearly with depth gives the depth, to the last plane."""
    z = np.concatenate([[0.0], 1.005 + np.arange(200.0)])
    stack = depth.make_stack(np.broadcast_to(z[None, :, None, None], (1, z.size, 2, 2)), z, (1,))
    for at in (0.0, 1.005, 20.505, 150.005, 198.7, z[-1]):
        np.testing.assert_allclose(depth._at(stack.images, stack.z, at), at, atol=0.02)
    np.testing.assert_allclose(depth._at(stack.images, stack.z, 1e3), z[-1])


def test_one_chunk_model_is_held_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """A chunk's model is made with its first block and freed with the next chunk's."""
    alive, most = weakref.WeakSet(), []

    class Counted(depth._ChunkModel):
        """A model that is counted."""

        def __init__(self, *args: object) -> None:
            """Count the models alive."""
            alive.add(self)
            most.append(len(alive))
            super().__init__(*args)

    monkeypatch.setattr(depth, "_ChunkModel", Counted)
    movie = _frames(np.full(320, 17.0))
    d = depth.stack_depth(movie, 2, 8.0, STACK, ORIGIN)  # chunks of 80 frames
    assert d.chunk_start.size == 4 and np.isfinite(d.z).all()
    assert most == [1] * 4


def _write_table(path: Path, stacks: dict[int, depth.ReferenceStack], **fields: object) -> Path:
    """Write a trial table with the paths' reference stacks as MATLAB saves them.

    Returns
    -------
    Path
        The table.
    """
    ref = {}
    for dmd, s in stacks.items():
        pages = s.images.swapaxes(0, 1).reshape(-1, *s.images.shape[2:])  # channels interleaved
        ref[f"DMD{dmd}"] = {
            "IM": pages.transpose(2, 1, 0),  # reversed again when it is written
            "Zs": s.z,
            "channels": np.array([s.channels], float),
        }
    save_struct_h5(path, {"savedr": str(path.parent), **fields, "slap2_info": {"ref_stack": ref}})
    return path


def _write_trial(folder: Path, stem: str, movie: np.ndarray, motion: float = 0.0) -> None:
    """Write a registered movie and the alignment fields that a sidecar needs."""
    pages = movie.reshape(-1, *movie.shape[2:])
    with h5py.File(folder / f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5", "w") as f:
        f.create_dataset("data", data=pages, chunks=(1, *pages.shape[1:]))
    n = movie.shape[0]
    save_struct_h5(
        folder / f"{stem}_ALIGNMENTDATA.h5",
        {
            "alignHz": HZ,
            "numChannels": 2.0,
            "DSframes": np.arange(1.0, n + 1),
            "motionDSc": np.full(n, motion),
            "motionDSr": np.zeros(n),
            "slap2": {"cropRow": ORIGIN[0] + 1, "cropCol": ORIGIN[1] + 1},
        },
    )


def test_table_stack_round_trip(tmp_path: Path) -> None:
    """A trial table's stack is read with its orientation, depths and channels."""
    table = _write_table(tmp_path / "trial_table.h5", {1: STACK})
    got = depth.load_table_stack(table, 1)
    np.testing.assert_array_equal(got.images, STACK.images)
    np.testing.assert_array_equal(got.z, Z)
    assert got.channels == (1, 2) and got.digest == STACK.digest
    assert depth.load_table_stack(table, 2) is None
    bare = tmp_path / "bare.h5"
    save_struct_h5(bare, {"savedr": str(tmp_path)})
    assert depth.load_table_stack(bare, 1) is None


def test_sidecars_follow_the_registration_and_the_stack(tmp_path: Path) -> None:
    """A sidecar holds the movie's depths; it is stale after a new registration, movie or stack."""
    z, _ = _depths(400)
    movie = _frames(z)
    _write_trial(tmp_path, "E1T1DMD1", movie)
    assert depth.read_depth(tmp_path, "E1T1DMD1") is None
    assert depth.read_depth(tmp_path, "E1T2DMD1") is None
    side = depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    assert side.name == "E1T1DMD1_STACKDEPTH-80Hz.h5"
    ref = depth.stack_depth(movie, 2, HZ, STACK, ORIGIN)
    got = depth.read_depth(tmp_path, "E1T1DMD1", STACK.digest)
    for name in ("z", "z_fast", "z_sd", "chunk_z", "chunk_corr"):
        np.testing.assert_allclose(getattr(got, name), getattr(ref, name), rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(got.chunk_start, ref.chunk_start)
    assert got.channels == ref.channels
    np.testing.assert_allclose(
        [got.placement.row, got.placement.col, got.placement.corr, got.placement.z],
        [ref.placement.row, ref.placement.col, ref.placement.corr, ref.placement.z],
    )
    before = side.stat().st_mtime_ns
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", STACK) == side
    assert side.stat().st_mtime_ns == before  # up to date: kept
    # another stack
    other = depth.make_stack(STACK.images, Z + 1, (1, 2))
    assert depth.read_depth(tmp_path, "E1T1DMD1", other.digest) is None
    depth.write_sidecar(tmp_path, "E1T1DMD1", other)
    shifted = depth.read_depth(tmp_path, "E1T1DMD1", other.digest)
    np.testing.assert_allclose(shifted.z, ref.z + 1, atol=1e-4)
    # the movie written again, then the trial registered again
    os.utime(tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.h5", ns=(10**18, 10**18))
    assert depth.read_depth(tmp_path, "E1T1DMD1") is None
    depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    assert depth.read_depth(tmp_path, "E1T1DMD1") is not None
    _write_trial(tmp_path, "E1T1DMD1", movie, motion=0.5)
    assert depth.read_depth(tmp_path, "E1T1DMD1") is None
    assert not list(tmp_path.glob("*.partial"))


def test_a_movie_of_another_rate_is_refused(tmp_path: Path) -> None:
    """A movie whose frames are not the alignment's gets no sidecar."""
    movie = _frames(_depths(200)[0])
    _write_trial(tmp_path, "E1T1DMD1", movie)
    name = "E1T1DMD1_REGISTERED_DOWNSAMPLED"
    (tmp_path / f"{name}-80Hz.h5").unlink()
    with h5py.File(tmp_path / f"{name}-40Hz.h5", "w") as f:
        f["data"] = movie[::2].reshape(-1, *movie.shape[2:])
    with pytest.raises(ValueError, match="100 frames, its alignment 200"):
        depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    assert not list(tmp_path.glob("*STACKDEPTH*"))


@pytest.mark.parametrize("save_tif", [False, True])
def test_the_movie_of_the_recorded_format_is_used(save_tif: bool, tmp_path: Path) -> None:
    """An earlier registration's movie in the other format is not taken for the current one."""
    import tifffile

    from giant_python.registration.outputs import SETTINGS_ATTR

    first, second = _frames(np.full(200, 14.0)), _frames(np.full(200, 18.0))
    _write_trial(tmp_path, "E1T1DMD1", first if save_tif else second)
    tif = tmp_path / "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif"
    tifffile.imwrite(tif, (second if save_tif else first).reshape(-1, *first.shape[2:]))
    with h5py.File(tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5", "a") as f:
        f.attrs[SETTINGS_ATTR] = json.dumps({"saveTif": save_tif})
    depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    got = depth.read_depth(tmp_path, "E1T1DMD1", STACK.digest)
    np.testing.assert_allclose(got.placement.z, 18.0, atol=0.15)
    current = tif if save_tif else tif.with_suffix(".h5")
    current.unlink()  # only the earlier movie is left
    assert depth.read_depth(tmp_path, "E1T1DMD1") is None
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", STACK) is None


def test_a_movie_replaced_while_it_is_read_leaves_no_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The estimate of frames that are no longer the movie's is not saved as the movie's."""
    _write_trial(tmp_path, "E1T1DMD1", _frames(_depths(200)[0]))
    real = depth.stack_depth

    def replaced(movie: Path, *args: object) -> depth.StackDepth:
        """Estimate, with the movie written again meanwhile.

        Returns
        -------
        StackDepth
            The old movie's.
        """
        out = real(movie, *args)
        os.utime(movie, ns=(10**18, 10**18))
        return out

    monkeypatch.setattr(depth, "stack_depth", replaced)
    with pytest.raises(OSError, match="replaced"):
        depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    assert not list(tmp_path.glob("*STACKDEPTH*"))


def test_the_alignment_files_estimate_is_used_for_its_stack(tmp_path: Path) -> None:
    """No sidecar is written beside an estimate with the same stack, only for another stack."""
    movie = _frames(_depths(400)[0])
    _write_trial(tmp_path, "E1T1DMD1", movie)
    ref = depth.stack_depth(movie, 2, HZ, STACK, ORIGIN)
    with h5py.File(tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5", "a") as f:
        write_matlab_value(f, depth.DEPTH_GROUP, depth.depth_fields(ref, STACK))
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", STACK) is None
    got = depth.read_depth(tmp_path, "E1T1DMD1", STACK.digest)
    np.testing.assert_allclose(got.z, ref.z, atol=1e-5)
    other = depth.make_stack(STACK.images, Z + 1, (1, 2))
    assert depth.read_depth(tmp_path, "E1T1DMD1", other.digest) is None
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", other) is not None
    np.testing.assert_allclose(depth.read_depth(tmp_path, "E1T1DMD1").z, ref.z + 1, atol=1e-4)


def test_the_stack_around_the_trial_is_saved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stack 1 um below, at and above the trial is saved; a sidecar completes one without."""
    z, _ = _depths(400)
    movie = _frames(z)
    _write_trial(tmp_path, "E1T1DMD1", movie)
    ref = depth.stack_depth(movie, 2, HZ, STACK, ORIGIN)
    assert ref.planes.shape == (3, 2, *SHAPE)
    r, c = np.meshgrid(
        *(o + np.arange(n) for o, n in zip((ref.placement.row, ref.placement.col), SHAPE)),
        indexing="ij",
    )
    for i, d in enumerate((-1.0, 0.0, 1.0)):
        at = np.full(SHAPE, ref.placement.z + d - Z[0])
        for ch in range(2):
            smooth = gaussian_filter(VOLUME[ch], (0, depth.SMOOTH_PX, depth.SMOOTH_PX))
            want = 100 * map_coordinates(smooth, [at, r, c], order=3, mode="nearest")
            np.testing.assert_allclose(ref.planes[i, ch], want, rtol=0.05)
    adata = tmp_path / "E1T1DMD1_ALIGNMENTDATA.h5"
    with h5py.File(adata, "a") as f:
        write_matlab_value(f, depth.DEPTH_GROUP, depth.depth_fields(ref, STACK))
    got = depth.read_depth(tmp_path, "E1T1DMD1", STACK.digest)
    np.testing.assert_array_equal(got.planes, ref.planes)
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", STACK) is None
    # an estimate of before: still read, and completed by a sidecar
    with h5py.File(adata, "a") as f:
        del f[f"{depth.DEPTH_GROUP}/planes"]
    old = depth.read_depth(tmp_path, "E1T1DMD1", STACK.digest)
    assert old.planes is None and np.array_equal(old.z, got.z, equal_nan=True)
    side = depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    new = depth.read_depth(tmp_path, "E1T1DMD1", STACK.digest)
    np.testing.assert_allclose(new.planes, ref.planes, rtol=1e-4)
    with h5py.File(side, "a") as f:
        del f[f"{depth.DEPTH_GROUP}/planes"]
    replace = os.replace

    def locked(*_args: object) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(depth.os, "replace", locked)  # the one without is not taken for the new one
    with pytest.raises(PermissionError):
        depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    assert depth.read_depth(tmp_path, "E1T1DMD1").planes is None
    monkeypatch.setattr(depth.os, "replace", replace)
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", STACK) == side
    assert depth.read_depth(tmp_path, "E1T1DMD1").planes is not None
    monkeypatch.setattr(depth.os, "replace", locked)  # a complete one that another process wrote is
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", STACK, overwrite=True) == side


def test_no_images_near_an_end_of_the_stack(tmp_path: Path) -> None:
    """Within 1 um of an end of the stack there are none, and the estimate counts as complete."""
    movie = _frames(np.full(200, 10.4))
    _write_trial(tmp_path, "E1T1DMD1", movie)
    side = depth.write_sidecar(tmp_path, "E1T1DMD1", STACK)
    got = depth.read_depth(tmp_path, "E1T1DMD1")
    assert got.planes is None and got.placement.z < Z[0] + 1 and depth.is_complete(got, STACK)
    before = side.stat().st_mtime_ns
    assert depth.write_sidecar(tmp_path, "E1T1DMD1", STACK) == side
    assert side.stat().st_mtime_ns == before


@pytest.mark.parametrize("module", [depth, focus])
def test_worker_count_respects_the_platforms_limit(
    module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pool's size goes through pool_workers (Windows allows 61 processes)."""
    asked = []
    monkeypatch.setattr(module, "pool_workers", lambda n: asked.append(n) or 1)
    monkeypatch.setattr(module, "_sidecar_job", lambda job: (job[1], None, None))
    stems = [f"E1T{t}DMD1" for t in range(1, 71)]
    args = (tmp_path / "trial_table.h5", tmp_path) if module is depth else (tmp_path,)
    done = module.write_sidecars(*args, workers=64, stems=stems)
    assert asked == [64] and len(done) == 70


def test_stack_depth_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The command writes every trial-path's sidecar and fails for a path without a stack."""
    from giant_python.cli import main

    moco = tmp_path / "motion_correction"
    moco.mkdir()
    table = _write_table(tmp_path / "trial_table.h5", {1: STACK, 2: STACK}, filename="x.dat")
    assert main(["stack-depth", str(table), "--moco", str(moco)]) == 1  # nothing registered
    movie = _frames(_depths(200)[0])
    for stem in ("E1T1DMD1", "E1T1DMD2"):
        _write_trial(moco, stem, movie)
    assert main(["stack-depth", str(table), "--moco", str(moco)]) == 0
    assert "2 sidecars" in capsys.readouterr().out
    assert len(list(moco.glob("*_STACKDEPTH-80Hz.h5"))) == 2
    one = _write_table(tmp_path / "one.h5", {1: STACK}, filename="x.dat")
    assert main(["stack-depth", str(one), "--moco", str(moco)]) == 1
    assert "no reference stack of path 2" in capsys.readouterr().out

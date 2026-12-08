"""A synthetic registered raster session for the annotator's tests.

The session is a trial table and alignment files in GIAnT-MATLAB's layout, whose mean
images are one scene moved, dimmed or blurred by known amounts.
"""

from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage

FRAME = (60, 80)  # rows, cols of a registered frame
MARGIN = 8  # unimaged border of the frame


def scene(seed: int = 0) -> np.ndarray:
    """Return a smooth positive image from which the trials' frames are cut.

    Parameters
    ----------
    seed : int
        Seed of the random generator.

    Returns
    -------
    np.ndarray
        The image, (rows + 40, cols + 40).
    """
    rng = np.random.default_rng(seed)
    big = rng.random((FRAME[0] + 40, FRAME[1] + 40))
    return 2.0 + 20.0 * ndimage.gaussian_filter(big, 1.5)


def frame(
    base: np.ndarray,
    shift: tuple[int, int] = (0, 0),
    origin: tuple[int, int] = (0, 0),
    shape: tuple[int, int] = FRAME,
    gain: float = 1.0,
    blur: float = 0.0,
) -> np.ndarray:
    """Return one trial's two-channel mean image, (rows, cols, 2).

    The frame shows the scene from origin on, moved by shift
    (image[r, c] = scene[20 + origin + r - shift]), NaN in a border of
    :data:`MARGIN` px.

    Parameters
    ----------
    base : np.ndarray
        The scene the frame is cut from.
    shift : tuple[int, int]
        Row and column shift of the scene.
    origin : tuple[int, int]
        Row and column of the frame's top left corner in the scene.
    shape : tuple[int, int]
        Rows and columns of the frame.
    gain : float
        Factor the image is multiplied by.
    blur : float
        Standard deviation of the Gaussian blur in px; no blur if zero.

    Returns
    -------
    np.ndarray
        The float32 mean image, (rows, cols, 2), with the second channel half
        the first and NaN in a border of :data:`MARGIN` px.
    """
    r0 = 20 + origin[0] - shift[0]
    c0 = 20 + origin[1] - shift[1]
    img = base[r0 : r0 + shape[0], c0 : c0 + shape[1]].copy()
    if blur:
        img = ndimage.gaussian_filter(img, blur)
    img *= gain
    out = np.stack([img, 0.5 * img], -1).astype(np.float32)
    m = MARGIN
    out[:m] = out[-m:] = np.nan
    out[:, :m] = out[:, -m:] = np.nan
    return out


def _strings(f: h5py.File, name: str, grid: list[list[str]]) -> None:
    """Write a paths x trials grid of strings, column-major as MATLAB writes."""
    f.create_dataset(name, data=np.array(grid, dtype=object).T, dtype=h5py.string_dtype())


def write_alignment(
    path: str | Path,
    mean: np.ndarray,
    crop: tuple[float, float] = (0, 0),
    failed: bool = False,
    motion: np.ndarray | None = None,
) -> None:
    """Write an alignment file with the fields the annotator reads."""
    n = 160
    rng = np.random.default_rng(abs(hash(Path(path).name)) % 2**32)
    motion = 0.3 * rng.standard_normal((2, n)) if motion is None else motion
    with h5py.File(path, "w") as f:
        # MATLAB channels x rows x cols -> h5py (cols, rows, channels)
        f["meanIM"] = np.ascontiguousarray(mean.transpose(1, 0, 2))
        f["motionDSr"] = motion[0][None]
        f["motionDSc"] = motion[1][None]
        f["recNegErr"] = (0.01 * rng.standard_normal(n))[None]
        f["registrationFailed"] = np.array([[int(failed)]], np.int8)
        f["alignHz"] = np.array([[80.0]])
        g = f.create_group("slap2")
        g["cropRow"] = np.array([[float(crop[0])]])
        g["cropCol"] = np.array([[float(crop[1])]])
        for k, v in (("X", 1.0), ("Y", -2.0), ("Z", 0.5)):
            g[f"onlineMotion{k}shift"] = np.full((1, n), v)


def make_session(
    tmp: str | Path,
    trials: Sequence[dict[str, object] | None],
    n_paths: int = 1,
    failed: Sequence[int] = (),
) -> Path:
    """Write a session and return its trial table's path.

    Parameters
    ----------
    tmp : Path
        Folder to write into (savedr).
    trials : list of dict
        One entry per trial: keyword arguments of :func:`frame` (shift,
        origin, shape, gain, blur); None for a trial
        without files.
    n_paths : int
        Paths, all with the same trials.
    failed : sequence of int
        Zero-based trials flagged in the table's registration_failed.

    Returns
    -------
    Path
    """
    tmp = Path(tmp)
    moco = tmp / "motion_correction"
    moco.mkdir(parents=True, exist_ok=True)
    base = scene()
    n = len(trials)
    reg, ada, raw = [], [], []
    for d in range(n_paths):
        reg.append([])
        ada.append([])
        raw.append([])
        for t, kw in enumerate(trials):
            stem = f"E1T{t + 1}DMD{d + 1}"
            raw[d].append(f"acq{1 + t // 3}_DMD{d + 1}.dat")
            if kw is None:
                reg[d].append("")
                ada[d].append("")
                continue
            reg[d].append(f"{stem}_REGISTERED_DOWNSAMPLED-80Hz.h5")
            ada[d].append(f"{stem}_ALIGNMENTDATA.h5")
            origin = kw.get("origin", (0, 0))
            write_alignment(moco / ada[d][-1], frame(base, **kw), crop=origin)
    table = tmp / "trial_table.h5"
    with h5py.File(table, "w") as f:
        f["row_major"] = np.array([[0]], np.uint8)
        _strings(f, "filename", raw)
        _strings(f, "motion_correction/fn_reg_ds", reg)
        _strings(f, "motion_correction/fn_adata", ada)
        flags = np.zeros((n_paths, n), np.int8)
        flags[:, list(failed)] = 1
        f["motion_correction/registration_failed"] = flags.T
        f.create_dataset("savedr", data=str(tmp), dtype=h5py.string_dtype())
        f["slap2_info/trial_start_time_inferred"] = (730000.0 + np.arange(n) * 20 / 86400)[None]
    return table

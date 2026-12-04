"""A small completed SILo run for the tests of ``giant silo-view``.

Two channels, three saved sources, two removed ones (one by the kinetics
test, one by the evidence test), a plan file with one more seed that was
never extracted, one ROI and a per-trial summary: everything the page asks
for, with known values. Of the three trials the first was extracted, the
second was dropped by the alignment check (its image is two columns
narrower and starts two columns later on the raster) and the third was
not given to SILo (registration failed).
"""

from pathlib import Path

import h5py
import numpy as np

H, W = 20, 30
N_TRIALS, N_FRAMES = 3, 40
CENTRES = np.array([[5.0, 6.0], [10.0, 15.0], [14.0, 24.0]])
REJECTED = np.array([[3.0, 20.0], [16.0, 8.0]])  # kinetics, evidence
UNUSED = np.array([17.2, 27.4])  # in the plan only
ROI = (slice(2, 6), slice(24, 29))
SHIFTS = np.array([[0.5, -0.25], [1.0, -2.5], [np.nan, np.nan]])
OFFSET = np.array([[0, 0], [0, 2], [0, 0]])
CORR = np.array([0.99, 0.5, np.nan])


def mean_images() -> np.ndarray:
    """The session's mean images, (channels, H, W)."""
    return np.stack([np.full((H, W), 7.0), 11.0 + activity()])


def activity() -> np.ndarray:
    """The combined activity image."""
    act = np.zeros((H, W))
    act[1:-1, 1:-1] = np.random.default_rng(0).normal(size=(H - 2, W - 2))
    for c in np.vstack([CENTRES, REJECTED]):
        act[int(c[0]), int(c[1])] = 30.0
    act[0], act[-1] = np.nan, np.nan
    return act


def _put(g, name: str, a) -> None:
    """Write ``a`` as MATLAB would (h5py shows the axes reversed)."""
    a = np.asarray(a)
    g.create_dataset(name, data=a.T if a.ndim > 1 else a)


def footprint(centre) -> np.ndarray:
    """A footprint of unit sum: 3 x 3 pixels around ``centre``."""
    img = np.zeros((H, W), np.float32)
    r, c = (int(v) for v in centre)
    img[r - 1 : r + 2, c - 1 : c + 2] = 1.0
    img[r, c] = 4.0
    return img / img.sum()


def trace(kind: str, source: int, channel: int) -> np.ndarray:
    """The known trace of a source (``channel`` zero-based)."""
    base = {"dF_ls": 1, "dF_denoised": 2, "events": 3, "F0": 4, "F0_core": 5}
    t = np.arange(N_TRIALS * N_FRAMES, dtype=np.float64)
    return 1000 * base[kind] + 100 * channel + 10 * source + t / 1000


def _write_table(root: Path) -> None:
    """The session's trial table and the alignment file of the trial
    whose registration failed, next to the run folder."""
    moco = root / "motion_correction"
    moco.mkdir()
    text = h5py.string_dtype()

    def names(suffix):
        """One name per trial of the one path, as MATLAB writes them."""
        v = [[f"E1T{t + 1}DMD1{suffix}"] for t in range(N_TRIALS)]
        return np.array(v, dtype=text)

    with h5py.File(root / "trial_table.h5", "w") as f:
        f["filename"] = names(".dat")
        f["savedr"] = np.array([[str(root)]], dtype=text)
        g = f.create_group("motion_correction")
        g["fn_reg_ds"] = names("_REGISTERED_DOWNSAMPLED-80Hz.h5")
        g["fn_adata"] = names("_ALIGNMENTDATA.h5")
        g["registration_failed"] = np.array([[0], [0], [1]], np.int8)
    with h5py.File(moco / "E1T3DMD1_ALIGNMENTDATA.h5", "w") as f:
        # h5py shows (cols, rows, channels)
        f["meanIM"] = np.full((W, H, 2), 9.0, np.float32)


def write_run(
    root: Path,
    plan: bool = True,
    per_trial: bool = True,
    table: bool = False,
) -> Path:
    """Write the run under ``root`` and return its folder (``table``:
    also the session's trial table next to it)."""
    out = Path(root) / "run"
    out.mkdir(parents=True)
    n, total = CENTRES.shape[0], N_TRIALS * N_FRAMES
    fp = np.stack([footprint(c) for c in CENTRES])
    act = activity()
    if table:
        _write_table(Path(root))
    with h5py.File(out / "experiment_summary.h5", "w") as f:
        f.attrs["baseline_source"] = "network"
        p = f.create_group("params")
        for k, v in (
            ("numChannels", 2),
            ("activityChannel", 2),
            ("analyzeHz", 200.0),
            ("minKineticScore", 0.2),
            ("minSourceEventRate", 2.0),
            ("wmfPeakth", 5.0),
        ):
            p[k] = np.array([[v]])
        p["peakMethod"] = "wmf"
        p["validKernel"] = np.ones((5, 5))
        g = f.create_group("Path1")
        vis = "visualizations"
        _put(g, f"{vis}/act_im", act[None])
        mean = mean_images()  # (ch, r, c)
        _put(g, f"{vis}/mean_im", mean[:, None])
        _put(g, f"{vis}/F0_im", (mean / 2).astype(np.float32)[:, None])
        zeros = np.zeros(n)
        _put(g, f"{vis}/act_im_peaks", np.column_stack([zeros, CENTRES]))
        fi = "frame_info"
        _put(
            g,
            f"{fi}/trial_num_frames",
            np.full((N_TRIALS, 1), N_FRAMES, np.int32),
        )
        discard = np.zeros((total, 1), np.int8)
        discard[:5] = 1
        _put(g, f"{fi}/discard_frames", discard)
        ramp = np.tile(np.linspace(0.0, 1.0, N_FRAMES), N_TRIALS)
        _put(g, f"{fi}/offlineXshifts", (3 * ramp)[:, None])
        _put(g, f"{fi}/offlineYshifts", (2 * ramp)[:, None])
        centroid = CENTRES + 0.25
        _put(g, "sources/spatial/coords", np.column_stack([zeros, centroid]))
        _put(g, "sources/spatial/profiles", fp[:, None])
        for kind in ("dF_ls", "dF_denoised", "events", "F0", "F0_core"):
            a = np.stack(
                [[trace(kind, s, c) for c in range(2)] for s in range(n)]
            )  # (sources, channels, frames)
            _put(g, f"sources/temporal/{kind}", a)
        t = "sources/temporal"
        _put(g, f"{t}/SNR", np.arange(1.0, n + 1)[:, None])
        _put(g, f"{t}/kinetic_score", np.full((n, 1), 0.8))
        _put(g, f"{t}/kinetic_n_events", np.full((n, 1), 12, np.int32))
        r = "sources/rejected"
        m = REJECTED.shape[0]
        _put(g, f"{r}/seed_coords", np.column_stack([np.zeros(m), REJECTED]))
        _put(g, f"{r}/weak", np.array([[0], [1]], np.int8))
        _put(g, f"{r}/kinetic_score", np.array([[0.05], [0.9]]))
        _put(g, f"{r}/kinetic_n_events", np.array([[40], [1]], np.int32))
        _put(g, f"{r}/SNR", np.array([[3.0], [0.4]]))
        _put(g, f"{r}/event_rate", np.array([[20.0], [0.5]]))
        mask = np.zeros((1, 1, H, W), np.uint8)
        mask[0, 0][ROI] = 1
        _put(g, "user_rois/mask", mask)
        g["user_rois/labels"] = np.array(
            [["soma1"]], dtype=h5py.string_dtype()
        )
        roi_f = np.stack([[trace("dF_ls", 7, c) for c in range(2)]])
        _put(g, "user_rois/F", roi_f)
        _put(g, "user_rois/Fsvd", roi_f + 1)
    if per_trial:
        with h5py.File(out / "per_trial_summary.h5", "w") as f:
            snr = np.arange(n * N_TRIALS, dtype=np.float64)
            snr = snr.reshape(n, N_TRIALS)
            snr[0, 1] = np.nan
            # MATLAB's (trials, sources): h5py shows (sources, trials)
            _put(f, "Path1/sources/temporal/per_trial_SNR", snr.T)
            # each trial's images in the session's frame: trial t is the
            # session's image plus t; the third trial has none
            mean = mean_images()
            add = np.arange(N_TRIALS, dtype=np.float64)
            add[2] = np.nan
            vis = "Path1/visualizations"
            tm = mean[None] + add[:, None, None, None]
            _put(f, f"{vis}/per_trial_mean_im", tm[:, :, None])
            _put(
                f, f"{vis}/per_trial_F0_im", (tm / 2).astype("f4")[:, :, None]
            )
            ta = act[None] + add[:, None, None]
            _put(f, f"{vis}/per_trial_act_im", ta[:, None])
    if plan:
        (out / "silo" / "plan").mkdir(parents=True)
        with h5py.File(out / "silo" / "plan" / "path1.h5", "w") as f:
            every = np.vstack([CENTRES + 0.2, REJECTED - 0.1, UNUSED[None]])
            seeds = np.column_stack(
                [np.ones(len(every)), every, np.full(len(every), 1.5)]
            )
            f["sources/seeds"] = seeds
            pix = np.floor(every[:-1] + 0.5).astype(np.int32)
            f["sources/rows"], f["sources/cols"] = pix[:, 0], pix[:, 1]
            f.attrs["corr_thresh"] = 0.9
            a = f.create_group("alignment")
            a["shifts"], a["frame_offset"], a["corr"] = SHIFTS, OFFSET, CORR
            a["keep_trials"] = np.array([1, 1, 0], np.uint8)
            a["valid_trials"] = np.array([0], np.int32)
            a["act_valid_pix"] = np.array([0.5, 0.25, np.nan])
            a["template_trials"] = np.array([0], np.int32)
        # the images before the trial-to-trial alignment, of the two
        # trials SILo was given; the second is two columns narrower
        (out / "silo" / "localize").mkdir()
        for t, width in ((0, W), (1, W - 2)):
            name = out / "silo" / "localize" / f"path1_trial{t + 1:04d}.h5"
            m = np.full((H, width, 2), 100.0 + t, np.float32)
            m[..., 1] += 0.5
            with h5py.File(name, "w") as f:
                f["mean_im"] = m
                f["half_ims"] = np.stack([m - 1, m + 1])
                f["act_im"] = act[:, :width] + t
    return out

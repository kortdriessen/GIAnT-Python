"""Register one SLAP2 raster trial (alignAsync of MultiRoiRegistration).

The trial's frames are registered sequentially, as in GIAnT-MATLAB: each DS
frame is matched to the mean of the initial and running templates, starting
from the previous frame's rounded motion with a search radius of
``max(|init|, clip_shift)``; its registered image is then added to the
running template. With compensate_online, frames are formed with the
online motion correction undone line by line (see :mod:`.compensation`).

Frames without valid samples (e.g. before a late recording start) are
missing frames: they get NaN motion and an all-NaN movie frame and are not
matched, so they change neither the template nor the next frame's start,
nor registrationFailed. MATLAB gives them an arbitrary finite motion
(the edge of the search range); their registered images are NaN there too.
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from ..io.slap2_raster import (
    RasterLayout,
    raster_layout,
    read_line_offsets,
    read_raster_samples,
)
from ..models.params import MultiRoiRegistrationParams
from .compensation import compensation_record
from .depth import DEPTH_GROUP, DepthEstimator, ReferenceStack, depth_fields
from .focus import chunk_bounds, focus_fields, focus_statistics
from .frames import FrameFormer
from .growth import FrameCache, Grower, GrowthQC, seeds_from_consensus
from .interpolation import interp_frame
from .matching import (
    RegistrationError,
    correlation_map,
    peak_motion,
    shift_index,
    shift_tables,
)
from .outputs import (
    AlignmentFile,
    MovieWriter,
    downsample2,
    matlab_round,
    partial_path,
    publish,
    rec_neg_err,
    settings_record,
)
from .sources import CompensatedFrames, PlainFrames, has_samples, make_source
from .stats.io import stats_path
from .stats.worker import FAILED, StatsWorker
from .template import ConsensusResult, TemplateState, consensus, initial_template

log = logging.getLogger(__name__)


def matlab_colon(a: float, d: float, b: float) -> np.ndarray:
    """a:d:b as MATLAB computes it, symmetrically from both ends.

    Returns
    -------
    np.ndarray
        The values from a in steps of d up to b.
    """
    n = int(np.floor((b - a) / d + 1e-10))
    k = np.arange(n + 1)
    return np.where(k <= n / 2, a + k * d, (a + n * d) - (n - k) * d)


def matlab_linspace(a: float, b: float, n: int) -> np.ndarray:
    """linspace(a, b, n) with exact end points.

    Returns
    -------
    np.ndarray
        n evenly spaced values from a to b.
    """
    y = a + np.arange(n) * ((b - a) / (n - 1))
    y[0], y[-1] = a, b
    return y


@dataclass
class TrialRegistration:
    """Summary of one registered trial.

    Attributes
    ----------
    ds_frames : ndarray
        Line times of the registered frames.
    motion_r, motion_c : ndarray
        Row and column motion of each frame.
    peak : ndarray
        Peak correlation of each frame's match.
    registration_failed : bool
        Whether the motion's standard deviation exceeded 1.5 pixels.
    growth : GrowthQC or None
        How each frame was registered, with schedule='grow'.
    timings : dict
        Wall time in seconds of each phase.
    """

    ds_frames: np.ndarray
    motion_r: np.ndarray
    motion_c: np.ndarray
    peak: np.ndarray
    registration_failed: bool
    growth: GrowthQC | None = None
    timings: dict = field(default_factory=dict)


class Timer:
    """Wall time of consecutive phases (synchronizing CUDA at each mark)."""

    def __init__(self, device: str | torch.device) -> None:
        """Start timing."""
        self.device = torch.device(device)
        self.times = {}
        self._last = time.perf_counter()

    def mark(self, name: str) -> None:
        """Record the time since the previous mark under name."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        self.times[name] = self.times.get(name, 0.0) + now - self._last
        self._last = now


def resolve_device(device: str) -> torch.device:
    """'auto' selects CUDA when available, else the CPU.

    Returns
    -------
    torch.device
        The device to compute on.

    Raises
    ------
    ValueError
        For a CUDA device that is not available.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda" and (
        not torch.cuda.is_available() or (dev.index or 0) >= torch.cuda.device_count()
    ):
        raise ValueError(f"CUDA device {device!r} is not available")
    return dev


def check_layout(layout: RasterLayout) -> None:
    """Reject recordings that registration does not support.

    Raises
    ------
    ValueError
        For more than one fast-z plane, or channel counts other than 1
        or 2.
    """
    if layout.fast_zs.size != 1:
        raise ValueError("only single-plane acquisitions are supported")
    if layout.num_channels not in (1, 2):
        raise ValueError("only one- or two-channel recordings are supported")


def check_recording(dat_path: str | Path) -> RasterLayout:
    """Read a recording's layout and reject it if it is not supported.

    Returns
    -------
    RasterLayout
        The layout, for the recording's trials (``register_trial(...,
        layout=...)``): reading it opens every file of a CYCLE-split
        recording, which takes seconds to tens of seconds.
    """
    layout = raster_layout(dat_path)
    check_layout(layout)
    return layout


def frame_times(
    first_line: float, last_line: float, dt: float, n_init: int
) -> tuple[np.ndarray, np.ndarray]:
    """Line times of the initial frames and of the registered (DS) frames.

    Parameters
    ----------
    first_line, last_line : float
        One-based line range of the trial (may be fractional).
    dt : float
        Lines per registered frame (line rate / alignHz).
    n_init : int
        Number of initial frames.

    Returns
    -------
    init, ds : ndarray of int
        round(linspace(first, last, n_init + 2)) without its ends, and
        ceil(first:dt:last).
    """
    init = matlab_round(matlab_linspace(first_line, last_line, n_init + 2))
    ds = np.ceil(matlab_colon(first_line, dt, last_line))
    return init[1:-1].astype(np.int64), ds.astype(np.int64)


def build_template(
    source: PlainFrames | CompensatedFrames,
    init: np.ndarray,
    params: MultiRoiRegistrationParams,
    dtype: torch.dtype,
) -> tuple[TemplateState, ConsensusResult]:
    """Build the initial template from the init frames of a source.

    Returns
    -------
    state : TemplateState
        The initial template and its sums.
    cons : ConsensusResult
        The pairwise matching that chose its frames.
    """
    window = source.window
    vals, fresh = source.frames(init)
    y = vals.sum(0)
    images = window.image(y, float("nan"))
    cons = consensus(
        y,
        fresh,
        images,
        window.rows,
        window.cols,
        params.init_search,
        dtype,
        keep=has_samples(vals),
    )
    state = initial_template(
        images,
        window.image(fresh, 0.0),
        cons,
        params.maxshift,
        params.min_samples,
    )
    log.info(
        "template from %d of %d frames (reference %d)",
        cons.members.size,
        init.size,
        cons.reference,
    )
    return state, cons


DS_HELD = 32
"""Downsampled frames an :class:`OutputSink` keeps on the device before
copying them to memory together."""


class OutputSink:
    """Accumulate per-frame outputs: movie pages, variance factors, means.

    The movie and the alignment file are written under temporary names and
    replace any existing pair only in :meth:`finish`.

    Parameters
    ----------
    movie_path, adata_path : str or Path
        Destinations.
    out_shape : (int, int)
        Registered frame shape.
    n_frames, n_channels : int
        Frames and channels.
    save_tif : bool
        Movie format.
    device : torch.device
        Where the mean images accumulate.
    movie_deflate, var_deflate : int
        Deflate levels of an HDF5 movie and of varFacDS (0: none).
    stats : StatsWorker, optional
        Accumulates the trial's summary statistics (:mod:`.stats`) from
        the frames as they are written (on a GPU, on a thread of its own).
    stats_path : Path, optional
        The trial's statistics file. Written with the movie when stats
        is given; otherwise an existing one is removed on publishing (it
        would describe an earlier registration).
    align_hz : float, optional
        Frame rate. When given, the templates of the loss of in-focus
        structure (:mod:`.focus`, per 10 s chunk) are summed as the frames
        are written, so that the movie is read back once for it.
    """

    def __init__(
        self,
        movie_path: str | Path,
        adata_path: str | Path,
        out_shape: tuple[int, int],
        n_frames: int,
        n_channels: int,
        save_tif: bool,
        device: torch.device,
        movie_deflate: int = 1,
        var_deflate: int = 1,
        stats: StatsWorker | None = None,
        stats_path: str | Path | None = None,
        align_hz: float | None = None,
    ) -> None:
        """Open the movie and the alignment file."""
        ho, wo = out_shape
        self._focus = None
        if align_hz is not None:
            bounds = chunk_bounds(int(n_frames), float(align_hz))
            self._focus_chunk = np.zeros(int(n_frames), int)
            for i, (a, b) in enumerate(bounds):
                self._focus_chunk[a:b] = i
            shape = (len(bounds), n_channels, ho, wo)
            self._focus = (np.zeros(shape), np.zeros(shape))
        self.stats = stats
        self.stats_path = None if stats_path is None else Path(stats_path)
        self.n_frames = int(n_frames)
        self.sum = torch.zeros(n_channels, ho, wo, device=device)
        self.count = torch.zeros(n_channels, ho, wo, device=device)
        self._movie_ds = np.full((n_frames, ho // 4, wo // 4), np.nan, dtype=np.float32)
        self._ds_held = []  # (frame, downsampled sum) still on the device
        self.movie = MovieWriter(
            movie_path,
            out_shape,
            n_frames * n_channels,
            save_tif,
            movie_deflate,
        )
        try:
            self.adata = AlignmentFile(adata_path, out_shape, n_frames, var_deflate)
        except BaseException:
            self.movie.abort()
            raise

    def add_missing(self, k: int) -> None:
        """Record frame k as missing: all-NaN pages and variance."""
        blank = torch.full(self.sum.shape[1:], float("nan"), device=self.sum.device)
        nan = float("nan")
        self.add(k, [blank] * self.sum.shape[0], blank, (nan, nan))

    def add(
        self,
        k: int,
        regs: torch.Tensor | Sequence[torch.Tensor],
        var_factor: torch.Tensor,
        motion: tuple[float, float] | np.ndarray | None = None,
    ) -> torch.Tensor:
        """Record frame ``k``'s registered channels; return their sum.

        ``regs`` is the frame's channels, ``(channels, rows, cols)`` or a
        sequence of ``(rows, cols)`` images. ``motion`` (row, column) is
        the frame's motion, which the summary statistics need.

        The frame's pages leave the device in one copy, and its
        downsampled sum (for ``recNegErr``) stays there until
        :data:`DS_HELD` frames have gathered: each copy waits for the
        device, and several processes that share one wait for each other.

        Returns
        -------
        torch.Tensor
            The sum of the frame's registered channels.
        """
        if not torch.is_tensor(regs):
            regs = torch.stack(list(regs))
        if regs.is_cuda:
            pages = torch.cat([var_factor[None], regs]).cpu().numpy()
            var_page, reg_pages = pages[0], pages[1:]
        else:  # in memory already: no copy
            var_page, reg_pages = var_factor.numpy(), regs.numpy()
        self.adata.write_var_factor(k, var_page)
        for page in reg_pages:
            self.movie.write(page)
        if self._focus is not None:
            ok = np.isfinite(reg_pages)
            ci = self._focus_chunk[k]
            self._focus[0][ci] += np.where(ok, reg_pages, 0.0)
            self._focus[1][ci] += ok
        good = ~torch.isnan(regs)
        self.sum += torch.where(good, regs, 0.0)
        self.count += good
        total = regs[0]
        for ch in range(1, regs.shape[0]):
            total = total + regs[ch]
        self._ds_held.append((k, downsample2(downsample2(total))))
        if len(self._ds_held) >= DS_HELD:
            self._release_ds()
        if self.stats is not None:
            self.stats.add(k, regs, var_factor, motion)
            if k == self.n_frames - 1:  # maps while the files are completed
                self.stats.finish()
        return total

    def _release_ds(self) -> None:
        """Copy the downsampled frames held on the device to memory."""
        if self._ds_held:
            frames = [k for k, _ in self._ds_held]
            block = torch.stack([d for _, d in self._ds_held])
            self._movie_ds[frames] = block.cpu().numpy()
            self._ds_held = []

    @property
    def movie_ds(self) -> np.ndarray:
        """``(frames, rows // 4, cols // 4)`` 4 x 4 block sums of each frame's summed channels.

        NaN for frames not added.
        """
        self._release_ds()
        return self._movie_ds

    @property
    def stats_seconds(self) -> float:
        """Time the statistics' worker spent on them."""
        return 0.0 if self.stats is None else self.stats.seconds

    def wait_stats_setup(self) -> None:
        """Wait until the statistics worker has finished reading raw samples."""
        if self.stats is not None:
            self.stats.wait_setup()

    def focus_templates(self) -> tuple[np.ndarray, np.ndarray] | None:
        """Per 10 s chunk, channel and pixel, the sum of the finite samples and their count.

        Returns
        -------
        (np.ndarray, np.ndarray) or None
            (chunks, channels, rows, cols) each; None without align_hz.
        """
        return self._focus

    def mean_image(self) -> np.ndarray:
        """Per-channel mean of the registered frames (meanIM).

        Returns
        -------
        np.ndarray
            The mean image of each channel, NaN where no frame had data.
        """
        mean = self.sum / torch.clamp(self.count, min=1)
        return mean.masked_fill(self.count < 1, float("nan")).cpu().numpy()

    def _write_stats(self, fields: dict) -> Path | None:
        """Finish the statistics and write them under a temporary name.

        Returns
        -------
        Path or None
            The temporary file (None without statistics).
        """
        if self.stats_path is None or self.stats is None:
            return None
        from .stats.io import alignment_digest, write_stats

        result = self.stats.finish().result()
        if result is FAILED:
            return None
        tmp = partial_path(self.stats_path)
        attrs = {
            "source": "registration",
            "movie": self.movie.path.name,
            "movie_size": int(self.movie.tmp.stat().st_size),
            "alignment": self.adata.path.name,
            "alignment_digest": alignment_digest(
                fields["DSframes"], fields["motionDSr"], fields["motionDSc"]
            ),
            "align_hz": float(fields["alignHz"]),
            "device": str(self.sum.device),
        }
        try:
            write_stats(tmp, result, attrs)
        except Exception:
            log.exception("summary statistics failed; continuing without")
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                log.exception("could not remove %s", tmp)
            return None
        return tmp

    def finish(self, fields: dict, settings: dict | None = None) -> None:
        """Complete the alignment file and publish it with the movie.

        And with the statistics file; a failure there is logged and the trial
        is published without statistics.
        """
        self.movie.close()
        self.adata.finish(fields, settings)  # while the maps are formed
        try:
            stats_tmp = self._write_stats(fields)
        except Exception:
            log.exception("summary statistics failed; continuing without")
            stats_tmp = None
        publish(self.movie, self.adata, stats_tmp, self.stats_path)

    def abort(self) -> None:
        """Discard the partial movie and alignment file."""
        if self.stats is not None:
            self.stats.cancel()
        try:
            self.movie.abort()
        finally:
            self.adata.abort()
            if self.stats_path is not None:
                partial_path(self.stats_path).unlink(missing_ok=True)


def register_sequential(
    source: PlainFrames | CompensatedFrames,
    state: TemplateState,
    ds: np.ndarray,
    params: MultiRoiRegistrationParams,
    sink: OutputSink,
    dtype: torch.dtype,
    chunk: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MATLAB's frame loop: match, resample, add to the template.

    Frames without valid samples are missing (NaN motion, all-NaN output)
    and skipped. A frame with samples whose correlation is undefined at
    every shift keeps the previous frame's motion, as the growth schedule
    gives such a frame its anchor's.

    Returns
    -------
    motion_r, motion_c, peak : ndarray
        Per-frame motion and peak correlation.

    Raises
    ------
    RegistrationError
        If the computed motion of a frame with a defined peak correlation
        contains NaN.
    """
    m = int(params.maxshift)
    window = source.window
    h, w = window.shape
    n = ds.size
    motion = np.zeros((3, n))
    init_r = init_c = 0
    prev = (0.0, 0.0)
    # the pixels' shifted positions for the usual search radius: the same
    # for every frame matched with it, so formed once, at the first such
    # frame (wider searches, as many numbers again as the tables they
    # index, are formed when needed)
    usual = int(round(params.clip_shift))
    usual_index = None
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        vals, fresh = source.frames(ds[a:b])
        present = has_samples(vals)
        mov = torch.sqrt(vals.sum(0))
        for i in range(b - a):
            if not present[i]:
                motion[:, a + i] = np.nan
                sink.add_missing(a + i)
                continue
            # the part of the template that the frame is matched to
            tmpl = state.matching_template((
                slice(m - init_r, m - init_r + h),
                slice(m - init_c, m - init_c + w),
            ))
            search = int(round(max(abs(init_c), abs(init_r), params.clip_shift)))
            if usual_index is None and search == usual:
                usual_index = shift_index(window.rows, window.cols, w, usual)
            # the tables are this call's only (wide searches make them
            # large): none is kept while the next frame's are formed
            corr = correlation_map(
                mov[i : i + 1],
                fresh[i : i + 1],
                shift_tables(
                    tmpl,
                    window.rows,
                    window.cols,
                    search,
                    dtype,
                    usual_index if search == usual else None,
                ),
                search,
            )
            # the peak is found in memory: one copy from the device
            # instead of one for each number read from it
            mot, pk = peak_motion(corr.cpu(), search)
            del corr, tmpl
            if torch.isnan(pk[0]):
                mr, mc = prev
            elif torch.isnan(mot).any():
                raise RegistrationError("Computed motion contains NaN.")
            else:
                mr, mc = init_r + float(mot[0, 0]), init_c + float(mot[0, 1])
            motion[:, a + i] = mr, mc, float(pk[0])
            prev = (mr, mc)
            # every channel is resampled in one pass, with the weights
            # (the same for all of them) formed once
            regs, var_factor = interp_frame(
                window.image(vals[:, i], float("nan")),
                window.image(fresh[i], 0.0),
                mr,
                mc,
                m,
            )
            state.add(sink.add(a + i, regs, var_factor, (mr, mc)))
            init_r = int(np.clip(matlab_round(mr), -m, m))
            init_c = int(np.clip(matlab_round(mc), -m, m))
        log.info("%d of %d frames", b, n)
    return motion[0], motion[1], motion[2]


def register_grow(
    source: PlainFrames | CompensatedFrames,
    state: TemplateState,
    cons: ConsensusResult,
    init: np.ndarray,
    ds: np.ndarray,
    params: MultiRoiRegistrationParams,
    sink: OutputSink,
    dtype: torch.dtype,
    timer: Timer | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, GrowthQC]:
    """Batched growth from seed frames, then rendering in frame order.

    Returns
    -------
    motion_r, motion_c, peak : ndarray
        Per-frame motion and peak correlation.
    qc : GrowthQC
        How each frame was registered.
    """
    timer = timer or Timer(source.former.device)
    cache = FrameCache(source, ds)
    sink.wait_stats_setup()
    source.former.release_samples()
    if source.former.device.type == "cuda":
        torch.cuda.empty_cache()
    present = cache.present()
    if not present.all():  # frames without samples are left out
        cache.keep(present)
    timer.mark("frames")
    motion = np.full((ds.size, 2), np.nan)
    qc = GrowthQC.missing(ds.size)
    grower: Grower | None = None
    if present.any():
        reach = 2 * max(3 * source.dt, source.former.layout.lines_per_cycle)
        seeds, candidates, independent = seeds_from_consensus(cons, init, ds[present], reach)
        grower = Grower(cache, state, params, seeds, candidates, dtype, independent)
        grown, qc = grower.run()
        timer.mark("grow")
        if params.polish:
            grown = grower.polish(params.polish_radius)
            timer.mark("polish")
        motion[present] = grown
        qc = qc.expanded(present)
    grower = None
    if source.former.device.type == "cuda":
        torch.cuda.empty_cache()
    m = int(params.maxshift)
    j = np.cumsum(present) - 1  # index of each frame in the cache
    for k in range(ds.size):
        last = k == ds.size - 1
        if not present[k]:
            if last:
                cache = None
                if source.former.device.type == "cuda":
                    torch.cuda.empty_cache()
            sink.add_missing(k)
            continue
        assert cache is not None
        regs = cache.registered(int(j[k]), motion[k], m)
        if last:
            cache = None
            if source.former.device.type == "cuda":
                torch.cuda.empty_cache()
        sink.add(k, [r for r, _ in regs], regs[0][1], motion[k])
    timer.mark("render")
    return motion[:, 0].copy(), motion[:, 1].copy(), qc.peak.copy(), qc


def motion_failed(motion_r: np.ndarray, motion_c: np.ndarray) -> bool:
    """registrationFailed: motion SD above 1.5 pixels on either axis.

    Missing frames (NaN motion) are left out. A trial of several frames
    with fewer than two of them with motion counts as failed, so that SILo
    skips it: it interpolates the motion with interp1, which needs two
    finite samples (it uses a one-frame trial's motion as a constant). This
    includes a trial in which no frame has samples, which MATLAB's drifting
    search-edge motion fails too.

    Returns
    -------
    bool
        True when the registration counts as failed.
    """
    ok = np.isfinite(motion_r) & np.isfinite(motion_c)
    if ok.sum() < min(2, ok.size):
        return True
    return bool(np.std(motion_c[ok], ddof=1) > 1.5 or np.std(motion_r[ok], ddof=1) > 1.5)


class _DepthReader:
    """The depth estimate of the written movie, from blocks read for another statistic.

    A failure is logged and leaves the trial without the estimate.
    """

    def __init__(
        self,
        stack: ReferenceStack,
        templates: tuple[np.ndarray, np.ndarray],
        align_hz: float,
        n_frames: int,
        origin: tuple[float, float],
    ) -> None:
        """Place the trial in the stack."""
        self.stack = stack
        self.estimator: DepthEstimator | None = None
        try:
            self.estimator = DepthEstimator(stack, templates, align_hz, n_frames, origin)
        except Exception:
            self._failed()

    def _failed(self) -> None:
        """Log the error being handled and give up the estimate."""
        log.exception("depth in the reference stack failed; saving without it")
        self.estimator = None

    def add(self, first: int, frames: np.ndarray) -> None:
        """Take a block of frames (frames, channels, pixels) of the movie."""
        if self.estimator is None:
            return
        try:
            self.estimator.add(first, frames)
        except Exception:
            self._failed()

    def fields(self) -> dict:
        """Return the alignment data field of the estimate.

        Returns
        -------
        dict
            stackDepth, or nothing after a failure.
        """
        if self.estimator is None:
            return {}
        try:
            return {DEPTH_GROUP: depth_fields(self.estimator.result(), self.stack)}
        except Exception:
            self._failed()
            return {}


def _movie_fields(
    sink: OutputSink,
    num_channels: int,
    align_hz: float,
    stack: ReferenceStack | None,
    origin: tuple[float, float],
) -> dict:
    """Return the fields measured on the written movie, read back once.

    The loss of in-focus structure (:mod:`.focus`) and, given the path's
    reference stack, the frames' depth in it (:mod:`.depth`). A failure is
    logged and the trial is saved without the field (SILo then computes the
    loss from the movie).

    Returns
    -------
    dict
        focusGain, focusLoss and stackDepth, or those that succeeded.
    """
    templates = sink.focus_templates()
    if templates is not None:
        # the movie stores each page as MATLAB does, (cols, rows)
        templates = tuple(np.swapaxes(t, -1, -2) for t in templates)
    depth = None
    if stack is not None and templates is not None:
        depth = _DepthReader(stack, templates, align_hz, sink.n_frames, origin)
    try:
        gain, loss = focus_statistics(
            sink.movie.tmp,
            num_channels,
            align_hz,
            templates,
            also=None if depth is None else depth.add,
        )
    except Exception:
        log.exception("loss of in-focus structure failed; saving without it")
        return {}
    return {**focus_fields(gain, loss), **({} if depth is None else depth.fields())}


def alignment_fields(
    layout: RasterLayout,
    source: PlainFrames | CompensatedFrames,
    ds: np.ndarray,
    motion_r: np.ndarray,
    motion_c: np.ndarray,
    sink: OutputSink,
    params: MultiRoiRegistrationParams,
    failed: bool,
    reference: ReferenceStack | None = None,
) -> dict:
    """Build the ALIGNMENTDATA struct, as MultiRoiRegistration saves it.

    With the path's reference stack, also the frames' depth in it.

    Returns
    -------
    dict
        The alignment data fields (meanIM, DSframes, motionDSr, motionDSc,
        registrationFailed, slap2, ...) by their MATLAB names.
    """
    m = int(params.maxshift)
    window = source.window
    h, w = window.shape
    record = {"enabled": np.int8(0)}
    if source.compensation is not None:
        record = compensation_record(source.compensation, source.references(ds))
    ho, wo = h + 2 * m, w + 2 * m
    x_off, y_off, z_off = read_line_offsets(layout, ds)
    return {
        "numChannels": float(layout.num_channels),
        "meanIM": sink.mean_image().astype(np.float32),
        "frametime": 1.0 / params.align_hz,
        "alignHz": float(params.align_hz),
        "DSframes": ds.astype(np.float64),
        "motionDSc": motion_c,
        "motionDSr": motion_r,
        "recNegErr": rec_neg_err(sink.movie_ds, params.align_hz),
        **_movie_fields(
            sink,
            layout.num_channels,
            params.align_hz,
            reference,
            (float(window.trim_rows[0] - m - 1), float(window.trim_cols[0] - m - 1)),
        ),
        "registrationFailed": failed,
        "slap2": {
            "Z_depths": layout.fast_zs.astype(np.float32),
            "cropRow": float(window.trim_rows[0] - m),
            "cropCol": float(window.trim_cols[0] - m),
            "viewC": np.repeat((np.arange(wo) + 1.0 - m)[None, :], ho, 0),
            "viewR": np.repeat((np.arange(ho) + 1.0 - m)[:, None], wo, 1),
            "trimRows": window.trim_rows.astype(np.float64),
            "trimCols": window.trim_cols.astype(np.float64),
            "onlineMotionXshift": x_off[:, None],
            "onlineMotionYshift": y_off[:, None],
            "onlineMotionZshift": z_off[:, None],
            "onlineCompensation": record,
            # the frames left out samples behind the DMD curtain
            "unlitMasked": np.int8(1),
            # raster pixels of the recording left out on request
            # (io.slap2_raster.raster_exclusion); they are in no frame
            "excludedPixels": np.float64(layout.n_excluded),
        },
    }


def open_trial(
    dat_path: str | Path,
    first_line: float,
    last_line: float,
    params: MultiRoiRegistrationParams,
    device: str | torch.device,
    mask_unlit: bool = True,
    layout: RasterLayout | None = None,
) -> tuple[RasterLayout, FrameFormer, np.ndarray, np.ndarray, int]:
    """Read a trial's samples and frame times.

    mask_unlit (default) marks the samples taken behind the DMD curtain
    invalid (see :func:`giant_python.io.slap2_raster.unlit_samples`), as
    registration does since slap2/unlitMasked; False keeps them, as in
    registrations made before.

    ``layout`` is the recording's layout if the caller has read it (the
    trials of a continuous recording are line ranges of one recording, and
    reading its layout opens every file of it); by default it is read from
    ``dat_path``. A supplied layout must include ``dat_path`` among its files.

    Returns
    -------
    layout : RasterLayout
        The recording's layout.
    former : FrameFormer
        Frame former over every cycle the trial's frames reach.
    init, ds : ndarray of int
        Initial and registered frame times.
    dtk : int
        Kernel time constant in lines.

    Raises
    ------
    ValueError
        If a supplied layout does not include ``dat_path``.
    """
    if layout is None:
        layout = raster_layout(dat_path)
    elif str(dat_path) not in layout.files:
        resolved = Path(dat_path).resolve()
        if not any(resolved == Path(file).resolve() for file in layout.files):
            raise ValueError(f"{dat_path} is not in the supplied layout")
    check_layout(layout)
    p = layout.lines_per_cycle
    dt = (1.0 / layout.line_period_s) / params.align_hz
    dtk = int(np.ceil(dt))
    init, ds = frame_times(first_line, last_line, dt, params.init_frames)
    dt_read = max(3 * dtk, p)
    lo = max(1, int(min(init.min(), ds.min())) - dt_read)
    hi = min(layout.total_lines, int(max(init.max(), ds.max())) + dt_read)
    c0, c1 = (lo - 1) // p, (hi - 1) // p + 1
    # samples behind the DMD curtain get no weight (see io.slap2_raster)
    samples = read_raster_samples(layout, (c0, c1), mask_unlit=mask_unlit)
    former = FrameFormer(layout, samples, c0, 1, device)
    del samples
    return layout, former, init, ds, dtk


def trial_stats(
    source: PlainFrames | CompensatedFrames, ds: np.ndarray, margin: int, n_channels: int
) -> StatsWorker | None:
    """Start the trial's statistics (:class:`.stats.worker.StatsWorker`).

    On a GPU their accumulator is set up on a thread of its own while the
    template is built, and then takes the registered frames there. A
    failure is logged and registration goes on without statistics.

    Returns
    -------
    StatsWorker or None
        The statistics worker, or None when it could not be started.
    """
    from .stats import new_accumulator

    try:
        return StatsWorker(
            lambda: new_accumulator(source, ds, margin, n_channels),
            source.former.device,
        )
    except Exception:  # e.g. no CUDA stream: registration goes on
        log.exception("summary statistics cannot start; continuing without")
        return None


def _template_and_sink(
    source: PlainFrames | CompensatedFrames,
    init: np.ndarray,
    ds: np.ndarray,
    params: MultiRoiRegistrationParams,
    dtype: torch.dtype,
    paths: tuple[str | Path, str | Path],
    stats: bool,
    timer: Timer,
) -> tuple[TemplateState, ConsensusResult, OutputSink]:
    """Start the statistics, build the template and open the outputs.

    The statistics are started if stats; the outputs are paths (movie,
    alignment file). The statistics are given up if either fails.

    Returns
    -------
    state : TemplateState
        The initial template and its sums.
    cons : ConsensusResult
        The pairwise matching that chose its frames.
    sink : OutputSink
        The opened outputs.
    """
    layout = source.former.layout
    m = int(params.maxshift)
    h, w = source.window.shape
    acc = trial_stats(source, ds, m, layout.num_channels) if stats else None
    try:
        state, cons = build_template(source, init, params, dtype)
        timer.mark("template")
        sink = OutputSink(
            paths[0],
            paths[1],
            (h + 2 * m, w + 2 * m),
            ds.size,
            layout.num_channels,
            params.save_tif,
            source.former.device,
            params.movie_deflate,
            params.var_factor_deflate,
            stats=acc,
            stats_path=stats_path(paths[0]),
            align_hz=params.align_hz,
        )
    except BaseException:
        if acc is not None:
            acc.cancel()
        raise
    return state, cons, sink


def register_trial(
    dat_path: str | Path,
    first_line: float,
    last_line: float,
    movie_path: str | Path,
    adata_path: str | Path,
    params: MultiRoiRegistrationParams | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    stats: bool = True,
    layout: RasterLayout | None = None,
    reference: ReferenceStack | None = None,
) -> TrialRegistration:
    """Register the lines first_line .. last_line of a recording.

    Parameters
    ----------
    dat_path : str or Path
        The trial's .dat file.
    first_line, last_line : float
        One-based line range of the trial. Kept fractional, as in MATLAB:
        trial tables of continuous recordings cut trials at linspace
        edges, and the frame times are ceil(first:dt:last).
    movie_path, adata_path : str or Path
        Destinations of the registered movie and the alignment data.
    params : MultiRoiRegistrationParams, optional
        Scientific settings (default: MATLAB's defaults).
    device : str or torch.device
        Where frames are formed and matched.
    dtype : torch.dtype
        Precision of the correlation sums.
    stats : bool
        Also compute the trial's summary statistics (:mod:`.stats`) while
        the movie is written, into <stem>_REGSTATS-<hz>Hz.h5 next to
        it (:func:`.stats.stats_path`). Without, an existing statistics
        file of the trial is removed.
    layout : RasterLayout, optional
        The layout of the recording of ``dat_path``
        (:func:`check_recording`), when the caller has read it; by default
        it is read here. Registering the trials of one recording with its
        layout read once gives the same outputs and saves that read for
        every trial.
    reference : ReferenceStack, optional
        The imaging path's reference stack. Given, the depth of each
        registered frame in it is estimated and saved in the alignment file
        (:mod:`.depth`); the registration itself does not use it.

    Returns
    -------
    TrialRegistration
        Motion and quality of the trial.
    """
    if params is None:
        params = MultiRoiRegistrationParams()
    device = torch.device(device)
    timer = Timer(device)
    layout, former, init, ds, dtk = open_trial(
        dat_path,
        float(first_line),
        float(last_line),
        params,
        device,
        layout=layout,
    )
    timer.mark("read")
    log.info("%s: %d frames", Path(dat_path).name, ds.size)
    source = make_source(
        layout,
        former,
        float(first_line),
        float(last_line),
        init,
        ds,
        dtk,
        params.compensate_online,
    )
    if source.compensation is not None:
        log.info(
            "undoing the online motion correction (%d x/y switches)",
            source.compensation.switch_lines.size,
        )
    state, cons, sink = _template_and_sink(
        source, init, ds, params, dtype, (movie_path, adata_path), stats, timer
    )
    qc = None
    try:
        if params.schedule == "grow":
            motion_r, motion_c, peak, qc = register_grow(
                source, state, cons, init, ds, params, sink, dtype, timer
            )
        else:
            motion_r, motion_c, peak = register_sequential(source, state, ds, params, sink, dtype)
            timer.mark("register")
        sink.movie.close()
        timer.mark("movie")
        failed = motion_failed(motion_r, motion_c)
        n_ok = int(np.isfinite(motion_r).sum())
        if n_ok < min(2, ds.size):
            log.warning(
                "%d of %d frames of %s have valid samples; failed",
                n_ok,
                ds.size,
                dat_path,
            )
        elif failed:
            log.warning("too much motion in %s; saving anyway", dat_path)
        fields = alignment_fields(
            layout, source, ds, motion_r, motion_c, sink, params, failed, reference
        )
        if qc is not None:
            fields["growthQC"] = qc.fields()
        sink.finish(fields, settings_record(params, layout.exclusion))
    except BaseException:
        sink.abort()
        raise
    timer.mark("alignment file")
    timer.times["stats (within)"] = sink.stats_seconds
    log.info("timings (s): %s", {k: round(v, 2) for k, v in timer.times.items()})
    return TrialRegistration(ds, motion_r, motion_c, peak, failed, qc, timer.times)

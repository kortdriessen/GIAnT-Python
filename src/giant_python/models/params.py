"""Scientific configuration and independent execution and annotation policy.

BandSiloParams contains only band science; SiloParams is the science
of raster SILo (SLAP2 multi-ROI) and SiloExecution how it runs.
ExecutionOptions controls scheduling/debug limits; AnnotationOptions
controls ROI use and GUI policy. Resolution copies inputs without retuning
the existing algorithm.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, fields
from numbers import Integral, Real
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import numpy as np

if TYPE_CHECKING:
    from ..extraction.raster.discards import FocusRule
    from ..extraction.raster.localization import RasterLocalizationParams
    from ..extraction.raster.plan import PlanParams
    from ..extraction.raster.solver import SolverOptions
    from ..extraction.raster.solver_setup import SolverParams
    from ..extraction.raster.trial_data import TrialLoadParams


def _positive(name: str, value: object, *, integer: bool = False) -> None:
    """Reject nonfinite, nonpositive, boolean, or nonnumeric values.

    Raises
    ------
    ValueError
        If value is not a positive finite number (a positive integer if integer).
    """
    kind = Integral if integer else Real
    if (
        isinstance(value, bool)
        or not isinstance(value, kind)
        or not math.isfinite(value)
        or value <= 0
    ):
        label = "positive integer" if integer else "positive finite number"
        raise ValueError(f"{name} must be a {label}")


def _nonnegative(name: str, value: object) -> None:
    """Reject nonfinite, negative, boolean, or nonnumeric values.

    Raises
    ------
    ValueError
        If value is not a finite nonnegative number.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite nonnegative number")


@dataclass
class BandSiloParams:
    """Scientific settings for the implemented SLAP2 band algorithm.

    Attributes
    ----------
    analyze_hz : float
        Temporal analysis rate in Hz.
    decay_tau_s : float
        Decay time constant in seconds, shared by localization filtering and
        convolution-constrained trace extraction. Saved as decayTau_s.
    baseline_window_s, denoise_window_s : float
        Baseline and temporal denoising windows in seconds.
    vif : float
        Noise-model variance inflation factor.
    d_xy : int
        Spatial downsampling / superpixel spacing in pixels.
    sparse_fac : float
        NMF sparsity factor, not its logarithm.
    peakth : float
        Peak threshold. Seven preserves the current implementation; this
        configuration split does not retune the algorithm.
    peak_buffer : int
        Peak exclusion buffer diameter in pixels.
    psf_dilation : int
        Positive dilation size selecting the bundled PSF template. Template
        availability is checked by the backend when loading the PSF.
    z_tol : float
        Positive z tolerance in microns: maximum absolute motion-bin z
        deviation from the median frame z for low-resolution frame selection.
    trace_beta_fraction : float
        Nonnegative event penalty relative to each trial's adjoint scale.
    trace_max_iter : int
        Maximum L-BFGS-B iterations per temporal optimization stage.
    trace_tolerance : float
        Positive optimizer objective/gradient tolerance.
    trace_debias : bool
        Refit selected events without L1 shrinkage (default False).
    trace_event_threshold : float
        Absolute event amplitude threshold for optional debias support.
    random_seed : int
        Nonnegative seed for the random motion-bin order used by source
        localization (NMF and Adam). Each DMD path and outer iteration
        draws from its own generator derived from this seed.

    Notes
    -----
    Scheduling, trial limits, logging and annotation policy are deliberately
    separate from science. Numerical defaults preserve the band algorithm.
    Sparse-superpixel background interpolation always uses cubic splines.
    Channel count is inferred from acquisition metadata; source activity
    extraction always uses channel zero. Production extraction always saves
    least-squares dF_ls alongside convolution dF_denoised and events.
    """

    analyze_hz: float = 100.0
    decay_tau_s: float = 0.15
    baseline_window_s: float = 4.0
    denoise_window_s: float = 1.0
    vif: float = 1.38
    d_xy: int = 5
    sparse_fac: float = math.exp(-3.0)
    peakth: float = 7.0
    peak_buffer: int = 3
    psf_dilation: int = 17
    z_tol: float = 1.5
    trace_beta_fraction: float = 0.01
    trace_max_iter: int = 500
    trace_tolerance: float = 1e-7
    trace_debias: bool = False
    trace_event_threshold: float = 1e-6
    random_seed: int = 0

    def __post_init__(self) -> None:
        """Validate values supported by the existing numerical path.

        Raises
        ------
        ValueError
            If a setting is outside what the band algorithm supports.
        """
        for name in (
            "analyze_hz",
            "decay_tau_s",
            "baseline_window_s",
            "denoise_window_s",
            "vif",
            "sparse_fac",
            "peakth",
            "z_tol",
            "trace_tolerance",
        ):
            _positive(name, getattr(self, name))
        for name in ("d_xy", "peak_buffer", "psf_dilation", "trace_max_iter"):
            _positive(name, getattr(self, name), integer=True)
        if not isinstance(self.trace_debias, bool):
            raise ValueError("trace_debias must be a bool")
        for name in ("trace_beta_fraction", "trace_event_threshold"):
            _nonnegative(name, getattr(self, name))
        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, Integral)
            or self.random_seed < 0
        ):
            raise ValueError("random_seed must be a nonnegative integer")


@dataclass
class MultiRoiRegistrationParams:
    """Scientific settings for SLAP2 raster registration.

    Field meanings and defaults follow GIAnT-MATLAB
    setParams('MultiRoiRegistration'); they are saved under their MATLAB
    names in the trial table's motion_correction/align_params.

    Attributes
    ----------
    align_hz : float
        Rate of the registered frames (alignHz).
    maxshift : int
        Largest motion in pixels; the output grid is padded by it.
    clip_shift : int
        Smallest search radius per frame around the previous frame's motion
        (clipShift).
    alpha : float
        Unused template decay (kept for parity with MATLAB's parameters).
    overwrite_existing : bool
        Re-register trials whose outputs exist. Otherwise existing outputs
        are kept if they were made with the same settings (all fields but
        this one), and registered again if not.
    save_tif : bool
        Save the registered movie as TIFF, as GIAnT-MATLAB does by default.
        Otherwise (the default) it is a deflated HDF5 /data, about 7x
        smaller, which GIAnT-MATLAB SILo also reads.
    ref_stack_template, is_revolt, include_integration_rois : bool
        MATLAB options not yet ported; must be False. (Without
        ref_stack_template, registration still estimates each frame's depth
        in the reference stack after matching the frames in the image
        plane: :mod:`giant_python.registration.depth`.)
    compensate_online : bool
        Undo the online motion correction line by line, so that frames
        spanning a change of the DMD offset are not blurred
        (compensateOnline). On by default for SLAP2 since 2026-12-04;
        ``False`` is GIAnT-MATLAB's default (for comparisons with it).
    init_frames : int
        Frames matched pairwise for the initial template (MATLAB: 40).
    init_search : int
        Largest shift of the pairwise matching (MATLAB: 3).
    min_samples : int
        Contributions a template pixel needs (MATLAB minSamps: 15).
    schedule : str
        'sequential' (MATLAB's frame loop, the default) or 'grow'
        (batched growth from seed frames, see
        :mod:`giant_python.registration.growth`).
    frames_per_front : int
        grow: frames taken from each island edge per sub-round.
    min_fronts : int
        grow: add seeds when fewer fronts remain.
    seed_accept_quantile : float
        grow: a seed's peak correlation and margin must reach this
        quantile of the aligned frames'.
    junction_jump_px : float or None
        grow: motion jump at a junction that triggers realignment
        (None: max(1, 99.9th percentile of per-frame steps)).
    polish : bool
        grow: rematch every frame to the final template without itself.
    polish_radius : int
        grow: search radius of the polish pass.
    var_factor_deflate : int
        Deflate level (0-9) of varFacDS in the alignment file; 0 stores
        it uncompressed, as MATLAB does. MATLAB's h5read decompresses
        transparently.
    movie_deflate : int
        Deflate level (0-9) of HDF5 movies (save_tif=False, the
        default); MATLAB writes 4.
    """

    align_hz: float = 80.0
    maxshift: int = 40
    clip_shift: int = 5
    alpha: float = 0.005
    overwrite_existing: bool = False
    save_tif: bool = False
    ref_stack_template: bool = False
    is_revolt: bool = False
    include_integration_rois: bool = False
    compensate_online: bool = True
    init_frames: int = 40
    init_search: int = 3
    min_samples: int = 15
    schedule: str = "sequential"
    frames_per_front: int = 1
    min_fronts: int = 16
    seed_accept_quantile: float = 0.1
    junction_jump_px: float | None = None
    polish: bool = False
    polish_radius: int = 2
    var_factor_deflate: int = 1
    movie_deflate: int = 1

    def __post_init__(self) -> None:
        """Validate values and reject options that are not ported.

        Raises
        ------
        ValueError
            If a setting is invalid.
        NotImplementedError
            If a MATLAB option that is not ported is True.
        """
        _positive("align_hz", self.align_hz)
        for name in (
            "maxshift",
            "clip_shift",
            "init_frames",
            "init_search",
            "min_samples",
            "frames_per_front",
            "min_fronts",
            "polish_radius",
        ):
            _positive(name, getattr(self, name), integer=True)
        _nonnegative("alpha", self.alpha)
        self._validate_growth_and_output()
        for name in (
            "overwrite_existing",
            "save_tif",
            "polish",
            "ref_stack_template",
            "is_revolt",
            "include_integration_rois",
            "compensate_online",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in (
            "ref_stack_template",
            "is_revolt",
            "include_integration_rois",
        ):
            if getattr(self, name):
                raise NotImplementedError(f"{name}=True is not supported yet in GIAnT-Python")

    def _validate_growth_and_output(self) -> None:
        """Validate the growth-schedule and output-compression settings.

        Raises
        ------
        ValueError
            If a setting is invalid.
        """
        if self.schedule not in ("sequential", "grow"):
            raise ValueError("schedule must be 'sequential' or 'grow'")
        if not 0 <= self.seed_accept_quantile < 1:
            raise ValueError("seed_accept_quantile must be in [0, 1)")
        if self.junction_jump_px is not None:
            _positive("junction_jump_px", self.junction_jump_px)
        for name in ("var_factor_deflate", "movie_deflate"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value <= 9:
                raise ValueError(f"{name} must be an integer from 0 to 9")

    def to_matlab(self) -> dict:
        """Return the parameters under GIAnT-MATLAB's align_params names.

        Returns
        -------
        dict
            MATLAB's parameter names and their values (numbers as float).
        """
        return {
            "alignHz": float(self.align_hz),
            "maxshift": float(self.maxshift),
            "clipShift": float(self.clip_shift),
            "alpha": float(self.alpha),
            "overwriteExisting": self.overwrite_existing,
            "saveTif": self.save_tif,
            "refStackTemplate": self.ref_stack_template,
            "isReVolt": self.is_revolt,
            "includeIntegrationROIs": self.include_integration_rois,
            "compensateOnline": self.compensate_online,
            "initFrames": float(self.init_frames),
            "initSearch": float(self.init_search),
            "minSamps": float(self.min_samples),
            "schedule": self.schedule,
            "framesPerFront": float(self.frames_per_front),
            "minFronts": float(self.min_fronts),
            "seedAcceptQuantile": float(self.seed_accept_quantile),
            "junctionJumpPx": (
                float("nan") if self.junction_jump_px is None else float(self.junction_jump_px)
            ),
            "polish": self.polish,
            "polishRadius": float(self.polish_radius),
            "varFactorDeflate": float(self.var_factor_deflate),
            "movieDeflate": float(self.movie_deflate),
        }


@dataclass
class ExecutionOptions:
    """Run policy, separate from scientific configuration.

    Attributes
    ----------
    max_workers : int
        Positive number of worker processes; preserves the default of six.
    verbose : bool
        Enable stage messages and progress bars.
    max_trials : int or None
        Positive debug limit per DMD. None processes all trials.
    device : str
        Torch device for registration: 'auto' (CUDA when available),
        'cpu', 'cuda' or 'cuda:N'. Band extraction ignores it.
    gpu_workers : int
        Trials registered at once on one CUDA device, each in its own
        process (default 1). Each process keeps to an equal share of the
        device's memory, and a trial that still runs out of it is
        registered again alone. On a 48 GB card, 6 were 1.7 times as fast
        as 1 on 20 s trials, with the same results.
    gpu_mps : str
        Whether several ``gpu_workers`` share the device through NVIDIA's
        Multi-Process Service, so that their calls run side by side
        instead of taking turns (see
        :mod:`giant_python.registration.mps`): ``'auto'`` (default) uses it
        where it can be started and goes on without it otherwise,
        ``'on'`` requires it, ``'off'`` never starts it. The results do
        not depend on it. Ignored with one worker and on the CPU.
    """

    max_workers: int = 6
    verbose: bool = False
    max_trials: int | None = None
    device: str = "auto"
    gpu_workers: int = 1
    gpu_mps: str = "auto"

    def __post_init__(self) -> None:
        """Validate scheduling and debug limits.

        Raises
        ------
        ValueError
            If a setting is invalid.
        """
        if self.gpu_mps not in ("auto", "on", "off"):
            raise ValueError("gpu_mps must be 'auto', 'on' or 'off'")
        _positive("max_workers", self.max_workers, integer=True)
        _positive("gpu_workers", self.gpu_workers, integer=True)
        if self.max_trials is not None:
            _positive("max_trials", self.max_trials, integer=True)
        if not isinstance(self.verbose, bool):
            raise ValueError("verbose must be a bool")
        if not isinstance(self.device, str) or not (
            self.device in ("auto", "cpu") or self.device.startswith("cuda")
        ):
            raise ValueError("device must be 'auto', 'cpu' or 'cuda[:N]'")


@dataclass
class AnnotationOptions:
    """ROI inclusion and GUI policy, separate from scientific settings.

    Attributes
    ----------
    enabled : bool
        Include user ROIs during extraction.
    interactive : bool or None
        Allow or forbid drawing; None retains backend auto-detection.
    """

    enabled: bool = False
    interactive: bool | None = None

    def __post_init__(self) -> None:
        """Validate the explicit and automatic annotation policies.

        Raises
        ------
        ValueError
            If a setting is invalid.
        """
        if not isinstance(self.enabled, bool):
            raise ValueError("enabled must be a bool")
        if self.interactive is not None and not isinstance(self.interactive, bool):
            raise ValueError("interactive must be a bool or None")


BandParamsInput = Optional[BandSiloParams | dict]
ExecutionInput = Optional[ExecutionOptions | dict]
AnnotationInput = Optional[AnnotationOptions | dict]
RegistrationParamsInput = Optional[MultiRoiRegistrationParams | dict]


REMOVED_SETTINGS = {
    "seed_shoulder_gain": (
        "seed_shoulder_gain was removed on 2026-12-23: the precision map's second round "
        "(seed_second_round_gain) replaced the shoulder test"
    ),
}
"""Settings that SiloParams no longer has, with what replaced them (:func:`removed_settings`)."""


def removed_settings(names: object) -> str | None:
    """Return why the removed settings among ``names`` are gone, or None if there are none.

    Parameters
    ----------
    names : iterable of str
        Setting names.

    Returns
    -------
    str or None
        The removed settings' messages, joined.
    """
    found = [REMOVED_SETTINGS[n] for n in sorted(set(names)) if n in REMOVED_SETTINGS]
    return "; ".join(found) or None


def _option_values(
    option: object,
    model: type[
        BandSiloParams
        | ExecutionOptions
        | AnnotationOptions
        | MultiRoiRegistrationParams
        | SiloParams
        | SiloExecution
    ],
) -> dict:
    """Copy a typed option or validate a strictly scoped dictionary.

    Parameters
    ----------
    option : object
        An instance of model, a dict of its fields, or None.
    model : type
        The options class.

    Returns
    -------
    dict
        The field values of option; empty for None.

    Raises
    ------
    TypeError
        If a dict has unknown fields, or option is neither model, dict nor None.
    """
    if option is None:
        return {}
    if isinstance(option, model):
        return asdict(option)
    if isinstance(option, dict):
        allowed = {item.name for item in fields(model)}
        unknown = option.keys() - allowed
        if unknown:
            why = removed_settings(unknown) if model is SiloParams else None
            raise TypeError(
                f"Unknown {model.__name__} fields: {unknown}" + (f" ({why})" if why else "")
            )
        return dict(option)
    raise TypeError(f"Expected {model.__name__}, dict, or None")


def resolve_band_options(
    params: BandParamsInput = None,
    execution: ExecutionInput = None,
    annotations: AnnotationInput = None,
) -> tuple[BandSiloParams, ExecutionOptions, AnnotationOptions]:
    """Resolve independent band science, execution and annotation options.

    Parameters
    ----------
    params : BandSiloParams, dict or None
        Scientific settings only. Routing, execution, annotation and unknown
        fields raise TypeError rather than being dispatched elsewhere.
    execution : ExecutionOptions, dict or None
        Run options or a dictionary containing only execution fields.
    annotations : AnnotationOptions, dict or None
        Annotation policy or a dictionary containing only annotation fields.

    Returns
    -------
    tuple of BandSiloParams, ExecutionOptions, AnnotationOptions
        Fresh validated objects. Caller inputs are never mutated, including
        when channel count or GUI interactivity is later resolved.
    """
    return (
        BandSiloParams(**_option_values(params, BandSiloParams)),
        ExecutionOptions(**_option_values(execution, ExecutionOptions)),
        AnnotationOptions(**_option_values(annotations, AnnotationOptions)),
    )


def resolve_registration_options(
    params: RegistrationParamsInput = None,
    execution: ExecutionInput = None,
) -> tuple[MultiRoiRegistrationParams, ExecutionOptions]:
    """Resolve registration science and execution options.

    Parameters
    ----------
    params : MultiRoiRegistrationParams, dict or None
        Scientific settings only; unknown fields raise TypeError.
    execution : ExecutionOptions, dict or None
        Run options.

    Returns
    -------
    tuple of MultiRoiRegistrationParams, ExecutionOptions
        Fresh validated objects.
    """
    return (
        MultiRoiRegistrationParams(**_option_values(params, MultiRoiRegistrationParams)),
        ExecutionOptions(**_option_values(execution, ExecutionOptions)),
    )


_SILO_STAGES = ("localize", "plan", "prepare", "solve", "collect")


def _odd(name: str, value: int) -> None:
    """Reject an even integer.

    Raises
    ------
    ValueError
        If value is even.
    """
    if value % 2 == 0:
        raise ValueError(f"{name} must be odd, not {value}")


def _effective_roi_unmixing(
    matrix: Optional[tuple[tuple[float, float], tuple[float, float]]],
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """Return ``matrix`` when it is a non-identity 2x2 mixing matrix, else ``None``.

    Parameters
    ----------
    matrix : tuple of ((float, float), (float, float)) or None
        Candidate 2x2 mixing matrix.

    Returns
    -------
    tuple of ((float, float), (float, float)) or None
        ``matrix`` if non-identity, otherwise ``None``.
    """
    if matrix is None:
        return None
    if np.array_equal(np.asarray(matrix, dtype=np.float64), np.eye(2)):
        return None
    return matrix


def _choice(name: str, value: object, allowed: tuple) -> None:
    """Reject a value that is not one of allowed.

    Raises
    ------
    ValueError
        If value is not in allowed.
    """
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, not {value!r}")


@dataclass(frozen=True)
class SiloParams:
    """Scientific settings of SILo for SLAP2 multi-ROI raster recordings.

    One parameter set for every stage of source extraction (localization,
    plan, trial loading, subproblem solving, collection). The defaults are
    GIAnT-MATLAB main's setParams('SILo') for SLAP2 (isSLAP2), with
    its modality defaults resolved (peakth 3, minKineticScore 0.2,
    photonScale 25); the footprint fit's variance term is the solver's
    default (footprint_variance='model' gives MATLAB's loss), the
    footprints' support is 5 x 5 (valid_kernel=3 is MATLAB's), and the
    summaries hold per-trial F0 images (f0_im_trim_s=None leaves them
    out, as MATLAB main does). MATLAB's names are given in brackets;
    :meth:`to_matlab` returns the params struct that SILo saves. The
    stages' own parameter types are derived with :meth:`plan_params`,
    :meth:`load_params`, :meth:`solver_params` and
    :meth:`localization_params`.

    baseline_source chooses the baseline of the whole run, and with it
    the defaults of the settings that go with it (each can still be set):

    ============================  ===============  ======================
    setting                       'median'         'network'
    ============================  ===============  ======================
    ``photon_scale``              25               ``'auto'`` (:math:`g_2`)
    ``localization_baseline``     ``'median'``     ``'network'``
    ``localization_surround``     True             False
    ``localization_null``         ``'none'``       ``'bootstrap'``
    ``peak_method``               'getactimpeaks'  ``'local_background'``
    ``localization_censor``       ``'none'``       ``'both'``
    ``localization_censor_scope`` ``'trial'``      ``'recording'``
    ``localization_censor_elongation`` False       True
    ``peak_th``                   3                3
    ``min_source_event_rate``     0                0
    ``baseline_mode``             ``'fit'`` (R0)   ``'gain'`` (N1)
    ``lam_z``                     0                1.5
    ``lam_level``                 ``'measured'``   ``'law'``
    ``variance_model``            ``'legacy'``     ``'law'``
    ``lam_per_frame``             False            True
    ``lam_center``                ``'median'``     ``'quiet'``
    ``lam_skew``                  ``'empirical'``  ``'campbell'``
    ``lam_corr_mode``             ``'constant'``   ``'footprint'``
    ``gain_prior_sd``             0.0              0.25
    ``skip_activity_floor``       False            True
    ``gain_full_activity``        False            True
    ``consistent_init``           False            True
    ``ls_mode``                   ``'ols'``        ``'wls'``
    ``debias_support``            ``'floor'``      ``'positive'``
    ============================  ===============  ======================

    ``activity_variance`` follows the resolved ``lam_z``: ``'fixed'`` when
    it is above 0, ``'model'`` (MATLAB's) otherwise.

    ``activity_variance`` follows the resolved ``lam_z``: ``'fixed'`` when
    it is above 0, ``'model'`` (MATLAB's) otherwise.

    'median' is MATLAB's SILo. 'network' uses the F0 network's
    baselines (slap2-f0 predict-registered): localization with the
    settings recommended in slap2-F0-network#6 (no surround, the bootstrap
    null, the variance floor kept) and the shape censor of co-active and
    noise maxima decided on the whole recording (both rules, with the
    elongation test), seeding where the recorded events exceed their local
    background (:mod:`~giant_python.extraction.raster.background_seeds`;
    since 2026-12-24; from 2026-12-11 at the maxima of their precision map,
    :mod:`~giant_python.extraction.raster.precision_map`; until then at
    Gaussian peaks of the activity image at peak_th 3 with the evidence
    test min_source_event_rate 2), and
    extraction with the network's baseline times one gain per pixel (N1),
    the variant that the baseline test of the SILo port (WP6) found within
    tolerance of refitting the baseline from the network's, and with the
    calibrated event penalty at ``lam_z`` 1.5, its SD predicted from the
    network's noise law (``lam_level='law'``; since 2026-12-05;
    ``lam_z=0`` gives the fixed penalty ``lam`` as before, and is the
    setting for comparisons with MATLAB). The object holds the resolved
    values, so ``dataclasses.replace`` keeps them: set ``lam_z=0`` and
    ``activity_variance='model'`` together when replacing.

    Attributes
    ----------
    baseline_source : {'median', 'network'}
        Baseline of the run: MATLAB's (moving median for localization,
        the solver's own fit for extraction) or the F0 network's, whose
        files are given at run time. Sets the defaults above. Not a MATLAB
        option.
    activity_channel : int
        One-based channel of the activity signal (activityChannel).
    analyze_hz : float
        Frame rate of extraction (analyzeHz).
    sigma_px : float
        Gaussian sigma of the PSF, pixels (sigma_px).
    d_xy : float
        How large sources can be, pixels (dXY); the selected disk around
        a source has radius ceil(2 d_xy) (selRadius).
    valid_kernel : int
        Side of the square around each source where the footprint fit may
        put intensity (odd; default 5; MATLAB's validKernel, which
        MATLAB hard-codes as 3 x 3). One setting for the whole run: it
        sets the
        plan's grouping zones (radius ceil(1.5 sigma_px +
        (valid_kernel - 1) / 2), :class:`PlanParams`) and the solver's
        footprints (SolverParams.valid_kernel) together. The footprint
        is hfilter blurring that support, so its width lies between
        0.9 sigma_px and sqrt((0.9 sigma_px)**2 + r**2),
        r = (valid_kernel - 1) / 2: 1.20 to 1.56 px with 3 at sigma_px
        1.33, up to 2.33 px with 5. 3 is the setting to compare with
        MATLAB.
    tau_s, tau2_s : float
        Decay time constants of the activity channel and of channel 2
        (tau_s, tau2_s).
    baseline_window_s : float
        Timescale of the baseline (baselineWindow_Glu_s).
    baseline_window_ca_s : float
        baselineWindow_Ca_s; recorded only, as in MATLAB's SILo.
    denoise_window_s : float
        Timescale over which signals may be smoothed (denoiseWindow_s).
    vif : float
        Variance inflation factor of localization (VIF).
    motion_thresh : float
        Registered frames whose motion error exceeds this are discarded
        (motionThresh).
    discard_initial_s : float
        Seconds discarded at the start of each trial (discardInitial_s).
    motion_discards : {'focus', 'recnegerr'}
        The rule that discards frames for motion. 'focus' (default since
        December 2026): frames that have lost at least
        focus_loss_thresh of their in-focus structure, focus_z_thresh
        robust SDs above the trial's noise, both channels and the trial's
        paths pooled (:mod:`giant_python.extraction.raster.discards`);
        frame-wide changes of brightness are kept. 'recnegerr':
        recNegErr above motion_thresh, MATLAB's rule (the setting to
        compare with MATLAB).
    focus_loss_thresh, focus_z_thresh : float
        The focal-shift rule's thresholds: the least share of the in-focus
        structure lost (0.1) and the least significance (4 robust SDs).
    nan_thresh : float
        Largest share of missing samples of an included pixel
        (nanThresh).
    peak_th : float or None
        Seed threshold, robust SDs of the activity image (peakth; 3 for
        SLAP2). Used by the plan's seeding and, unless
        localization_peak_th is set, by the per-trial peaks. None takes
        the default of baseline_source (3 with both; it was 8 with the
        network until 2026-11-28).
    min_peak_distance : int
        Minimum Chebyshev distance of seeds (minPeakDistance).
    localization_baseline : {'median', 'network'} or None
        Baseline of localization: MATLAB's moving median, or the F0
        network's ``*_BASELINE-80Hz.h5`` files (slap2-f0
        predict-registered), whose folder is given at run time. Not a
        MATLAB option. None takes baseline_source.
    localization_surround : bool or None
        Subtract the surround in the localization score (MATLAB's). None
        takes the default of baseline_source (True, or False with the
        network).
    localization_null : {'none', 'bootstrap'} or None
        Null calibration of the localization score. None takes the default
        of baseline_source ('none', or 'bootstrap' with the network).
    localization_null_draws, localization_null_seed : int
        Noise movies per trial of the bootstrap null, and the first seed.
    localization_null_scale : {'tail', 'sd'}
        Calibration of the bootstrap null.
    localization_variance_floor : bool
        Add the variance floor Vb to the score's variance (MATLAB's).
    localization_score : {'squared_maxima', 'soft_threshold'}
        Localization score (MATLAB's: 'squared_maxima').
    localization_soft_th : float
        Threshold of the soft-threshold score, robust SDs.
    localization_peak_th : float or None
        Threshold of the per-trial peaks; None uses peak_th.
    localization_sd : bool
        Use /sd from ``*_BASELINE-80Hz.h5`` (scaled by
        sqrt(varFacDS_t / mean_t(varFacDS))) in localization when
        present (default True; False keeps the fitted Vk slope).
    f0_unmix : bool
        Predict the F0 network's baselines from the activity channel
        without the other channel's bleed-through, in a two-colour
        recording with an unmixing_matrix (default True; giant silo
        --f0-ckpt). As recorded, the network takes the bleed-through into
        F0, and the unmixing subtracts it a second time. Without a matrix,
        with one channel or for baselines made beforehand it changes
        nothing.
    localization_censor, localization_censor_strength,
    localization_censor_u, localization_censor_wide_u,
    localization_censor_level, localization_censor_calibration,
    localization_censor_thresholds, localization_censor_sharp,
    localization_censor_decay, localization_censor_null,
    localization_censor_scope, localization_censor_elongation,
    localization_censor_pattern
        The localization's shape censor; see
        ``RasterLocalizationParams.censor`` and its ``censor_*`` fields.
        localization_censor, localization_censor_scope and
        localization_censor_elongation None take the default of
        baseline_source: off with the median baseline, both rules decided
        on the recording with the elongation test with the network (whose
        seeding uses the events it records). With it on, each
        localization file gets a record of its strong maxima
        (``*_maxima.npz`` beside it).
        localization_censor_strength None is 'calibrated' with
        peak_method 'local_background' (noise passes a strength equally
        often whatever the indicator's decay and the brightness, see
        :mod:`~giant_python.extraction.raster.event_strength`) and 'sd'
        (SDs of the filtered movie) otherwise, or when one of the two cuts
        is given without a unit; localization_censor_u and
        localization_censor_wide_u None are 4 and 5.3 in the first unit,
        6 and 8 in the second.
    trial_peaks : bool
        Fit each trial's peaks (Gaussians at the per-trial activity image's
        maxima). They feed only the per-trial summary's
        per_trial_act_im_peaks and per_trial_num_peaks; False
        leaves those out of the file.
    inter_trial_alignment : {'rigid', 'affine', 'patchwise'}
        Across-trial alignment (interTrialAlignment): a shift per
        trial, refined for the valid trials to an affine map or to a
        patchwise displacement field (see
        :mod:`~giant_python.extraction.raster.alignment`). With
        'patchwise' (the default; MATLAB's default is 'rigid') the
        localize stage also stores each trial's half images.
    align_patch_px : int
        Imaged pixels per patch of the patchwise field (alignPatchPx).
    peak_method : {'precision_map', 'local_background', 'getactimpeaks', 'wmf'} or None
        Seed where the recorded events exceed their local background
        ('local_background', the network's default; needs the
        recording-scope censor; one setting, seed_min_rate;
        :mod:`~giant_python.extraction.raster.background_seeds`), at the
        maxima of these events' precision map ('precision_map'; the same
        censor; :mod:`~giant_python.extraction.raster.precision_map`), the
        combined activity image with Gaussian fits ('getactimpeaks',
        MATLAB's and the median baseline's default) or the aligned trials
        with a whitened matched filter ('wmf'; it falls back to Gaussian
        seeding with fewer than four imaged valid trials) (peakMethod).
        None takes the default of baseline_source.
    seed_min_rate : float
        peak_method='local_background': the weakest source that counts,
        events per minute (2). The events at a seed must be 20 times more
        likely with a source there than with a local background that is
        denser there by up to this rate. Lower finds more weak sources and
        more false ones; the same value serves recordings of any length.
        Not a MATLAB option.
    seed_weak_rate : float
        peak_method='local_background': weaker sources, above this rate
        (events per minute, 1), are added to those of seed_min_rate where
        they stand apart from all others: 2.5 px from every seed and with
        their own spot in the map of the events. Not below seed_min_rate,
        or Infinity: none is added (Allen's seeding). Wisconsin fork; not
        a MATLAB option.
    seed_threshold : float
        The precision map's seed threshold at five trials, events per px²
        per minute (1.1); it falls as (5 / trials) ** 0.3 with the trials
        the plan combines (0.59 at 40). Lower finds rarer sources and
        more false ones. Not a MATLAB option.
    seed_trial_exponent : float
        The precision map's threshold falls as (5 / trials) **
        seed_trial_exponent (0.3; 0 keeps the same rate at any session
        length, so that long sessions do not seed rarer sources). Not a
        MATLAB option.
    seed_map_merge_px : float
        A precision-map seed closer than this to a higher one is dropped,
        and a second-round candidate this close to a seed is not tested
        (1.25 px; larger splits extended sources less often and resolves
        close pairs less often). Not a MATLAB option.
    seed_prominence_share : float
        A maximum of the precision map is a first-round seed when its
        prominence is at least this share of its height (0.1; between 0 and
        1). Larger splits extended release regions less often; the second
        round still tests the events around the other maxima. Not a MATLAB
        option.
    seed_second_round_gain : float
        The log-likelihood gain of its events at which the precision map's
        second round makes a place a seed: a source beside a brighter one,
        whether or not it makes a maximum of the map (50, a conservative
        choice; ``Infinity``: first round only). See
        :mod:`~giant_python.extraction.raster.residual_seeds`; it replaced
        the shoulder test (``seed_shoulder_gain``, removed 2026-12-23). Not
        a MATLAB option.
    seed_max_narrow_share : float
        A seed from the recorded events is removed before the solve when more
        than this share of what is recorded at it (within 2 px, nearest seed)
        was censored as narrow, which is photon noise (0.5, the default; 1:
        off). The two seedings count differently:

        * 'local_background': the narrow and the kept maxima are each counted
          less what their densities around the seed (2.5 to 5 px) give there,
          so a seed in noisy tissue can stay although most maxima near it are
          narrow (:func:`~giant_python.extraction.raster.background_seeds.narrow_excess`).
        * 'precision_map': the plain share of the maxima near it
          (:func:`~giant_python.extraction.raster.precision_map.narrow_seeds`).
          With this one, 0.5 removed 926 of 1079 seeds that the kinetics
          test rejects after the solve in eight V1 sessions (48 of 2918 kept
          sources) and none of 1633 injected sources' seeds in 19
          ground-truth sets, and shrank the largest solve groups
          (776266_0109b: 83 -> 35 and 109 -> 20 sources). Precision-map plans
          made before it were seeded with it off.

        Not a MATLAB option.
    seed_fit : {'local', 'matlab'}, optional
        Gaussian fits of the seeding and of the per-trial peaks: local fits
        run to convergence ('local', the default: seconds per path
        instead of minutes, sources nearer MATLAB's own), or MATLAB's
        capped joint fits ('matlab'). See
        :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks`.
        None takes the plan stage's default
        (:class:`~giant_python.extraction.raster.plan.PlanParams`).
    seed_merge_px : float, optional
        Reject a residual peak that ends closer than this many pixels to
        another peak (default 1.5, which keeps a source between pixels
        from being seeded two or three times; 0 is MATLAB's rule only).
        None takes the plan stage's default.
    seed_amplitude_rule : {'matlab', 'pixel'}
        The plan's final test of each fitted seed (see
        :func:`~giant_python.extraction.raster.peaks.get_act_im_peaks`):
        MATLAB's (its 2 x 2 pixel mean, which drops sharp peaks) or its
        value on its own pixel ('pixel', not in MATLAB).
    wmf_peak_th, wmf_dip, wmf_deblend_th : float
        Minimum WMF peak, intervening dip and deblending residual peak in
        robust SDs (``wmfPeakth``, ``wmfDip``, ``wmfDeblendth``). Set
        ``wmf_deblend_th`` to positive infinity to skip the fit.
    photon_scale : float or {'auto'} or None
        Raw counts per unit of the data (``photonScale``; 25 with
        ``'median'``, ``'auto'`` measuring each trial's single-photon
        pulse gain :math:`g_2` with ``'network'``).
    lam : float
        L1 penalty of the activity fit (``lambda``).
    lam_z : float or None
        Calibrated event penalty: above 0, each source's penalty is set
        from the noise of its own fit statistic, at ``lam_z``
        normal-equivalent SDs above its median, in place of ``lam``
        (which channel 2 keeps in legacy mode). 0 keeps ``lam`` (MATLAB's
        penalty); at most 37. Meant for ``activity_variance='fixed'``, its
        default when ``lam_z`` is above 0 (see
        ``docs/source/variance_and_interpolation.rst``). None takes the
        default of ``baseline_source`` (0, or 1.5 with the network).
    lam_shape : {'gamma', 'normal'}
        Tail of the statistic's noise that ``lam_z`` assumes: a gamma
        distribution fitted below the median (the default) or a normal
        one.
    lam_level : {'measured', 'law'} or None
        With ``lam_z`` above 0: where the SD of the statistic comes from.
        'measured' reads it below the statistic's median, per source (it
        takes in the source's own activity); 'law' predicts it from the
        F0 network's noise law (the slope of the network's variance
        against the baseline in each trial, computed from the baseline
        file's ``/sd`` and the alignment file's ``varFacDS`` when the
        trial is prepared) for every trial that has a slope, and uses the
        measured SD in the others (with a
        warning; so do all trials with ``baseline_mode='fit'``, which
        reads no baseline file). 'law' needs
        ``activity_variance='fixed'`` and cannot be combined with
        ``solver_sd``. None takes the default of ``baseline_source``
        ('measured', or 'law' with the network). Not a MATLAB option.
    law_correlation : float
        With ``lam_level='law'``: the variance of the statistic over the
        noise law's prediction for independent samples (the correlation
        between neighbouring pixels and frames that the prediction
        leaves out). Default 2.15, measured where the only activity is
        injected, on GFP and sensor recordings of two rigs.
    activity_variance : {'model', 'fixed'} or None
        Variance term of the activity fits: the model's (MATLAB's) or held
        fixed, as the debias refit and the footprint fit hold theirs. None
        takes 'fixed' when the resolved ``lam_z`` is above 0 and 'model'
        otherwise.
    phi : float
        Share of the event penalty kept in the debias refit (``phi``): of
        ``lam``, or with ``lam_z`` of each source's calibrated penalty.
    nmf_iter : int
        Outer iterations of the solver (nmfIter).
    min_baseline : float
        Lower bound of the baseline, normalized units (minBaseline).
    baseline_mode : {'fit', 'fixed', 'gain', 'gain_shared', 'fit_from'} or None
        How the solver finds the activity channel's baseline
        (SolverParams.baseline_mode): 'fit' is MATLAB's own fit (R0);
        the others start from the network's baseline (N0-N3 of the baseline
        test). None takes the default of baseline_source ('fit', or
        'gain' with the network). Not a MATLAB option.
    debias_variance : {'fixed', 'model'}
        Variance term of the debias refit (debiasVariance).
    footprint_variance : {'fixed', 'model'} or None
        Variance term of the footprint fit: held at the fit's start
        ('fixed') or following the model as in MATLAB ('model'). Not a
        MATLAB option. None (the default) takes the solver's default,
        SolverParams.footprint_variance ('fixed' since
        GIAnT-Python#23); the resolved value is what the object holds.
    baseline_knot_factor, baseline_penalty : float
        The solver's baseline spline (MATLAB's fixed values).
    min_kinetic_score : float
        Sources whose transients score below this in the kinetics test are
        removed after extraction (minKineticScore; 0 keeps all).
    min_source_snr : float
        The evidence test (not in MATLAB; 0, the default, turns it off):
        sources whose SNR (the solver's, averaged over the extracted
        trials) is below this are removed after extraction with those the
        kinetics test rejects. Meant for permissive seeding (a lower
        peak_th).
    min_source_event_rate : float or None
        The evidence test's other criterion (0: off; not in MATLAB):
        sources whose trace has fewer kinetics-test events per minute than
        this (events over the minutes of the trace's frames that were not
        discarded) are removed. A rate, so that it means the same in short
        and long recordings. None takes the default of baseline_source
        (0 with both; it was 2 with the network's Gaussian seeding until
        2026-12-11: the seeding from the recorded events tests each
        source's evidence itself).
    evidence_margin : float or None
        The evidence test judges only the sources seeded below peak_th
        + evidence_margin robust SDs (their seed height,
        :func:`~giant_python.extraction.raster.seeding.seed_heights`):
        stronger seeds are kept whatever their evidence. Default 2; None
        judges every source, as do the other seedings. Matters only
        when the evidence test is on. Not a MATLAB option.
    spot_link_px, spot_split_corr, spot_event_test, spot_min_snr,
    spot_min_events, spot_min_power, spot_compact_px
        The spot annotation that collect adds to the summary
        (:mod:`~giant_python.pipeline.silo_spots`,
        :mod:`~giant_python.extraction.raster.spots`): kept sources within
        spot_link_px form a spot. With spot_event_test single
        events of each multi-source spot (peaks spot_min_snr robust
        SDs high) are localized in the registered movie; with at least
        spot_min_events (at least 5) of them their positions decide
        between
        separate clusters ('close_pair') and one cloud. A spot is 'merge'
        (one source cut in two) when its sources' event trains correlate at
        spot_split_corr or more or its one cloud is no wider than
        spot_compact_px; 'continuum' when one cloud was found although
        the test had spot_min_power to see the sources as separate
        points; 'undecided' otherwise. The annotation does not change the
        sources or their traces. Not MATLAB options.
    min_frames : int
        Trials with fewer frames are loaded but not source-extracted
        (MATLAB's minFrames).
    f0_im_trim_s : float or None
        Per-trial F0 images: each selected pixel's final baseline averaged
        over the trial's kept frames, leaving out this many seconds at
        each end, where the baseline fit is biased (a trial too short for
        the trim is averaged whole). The summaries then hold
        visualizations/per_trial_F0_im and F0_im and the user
        ROIs' per_trial_F0 (GIAnT-MATLAB's spine-size branch,
        F0imTrim_s), the resting brightness that spine sizes are read
        from. None: no F0 images (GIAnT-MATLAB main). Default 1.
    user_rois : bool
        Read the session's annotations/annotations.h5 (soma masks and
        user ROIs; drawUserRois). ROIs are never drawn here: without a
        file the session has no user ROIs, as MATLAB's SILo without the
        GUI.
    variance_mode : {'freshness', 'kernel'}
        Per-sample variance multiplier finv in 200 Hz extraction:
        pooling-conserved exponential-kernel variance F2 / D^2
        ('kernel', the default) or MATLAB's 1 / D ('freshness').
    snr_mode : {'diagonal', 'projected'}
        Trace noise SD in activity_noise: WLS-projected residuals
        capturing spatial bilinear and short-lag temporal correlations
        ('projected', the default) or MATLAB's diagonal normal matrix
        ('diagonal').
    warp_interp : {'linear', 'cubic', 'cubic_clamped'}
        Spatial interpolation when warping trial images into the consensus
        frame and mapping 80 Hz network baselines: monotonicity-clamped
        Keys' bicubic ('cubic_clamped', the default), unclamped
        'cubic', or MATLAB's 'linear'.
    solver_sd : bool
        Scale finv by pooling-deattenuated network /sd when
        extracting with a network baseline that has /sd. Default
        False: the solver's event penalty lam is tuned to its own
        variance model in units of photon_scale, and with the
        network's larger variance on bright pixels it drops real events
        there (see ``docs/source/variance_and_interpolation.rst``). Not
        with ``lam_level='law'`` and ``lam_z`` above 0 (the noise law is
        measured against the unscaled ``finv``).
    """

    activity_channel: int = 1
    analyze_hz: float = 200.0
    sigma_px: float = 1.33
    d_xy: float = 3.0
    valid_kernel: int = 5
    tau_s: float = 0.024
    tau2_s: float = 0.15
    baseline_window_s: float = 4.0
    baseline_window_ca_s: float = 4.0
    denoise_window_s: float = 0.2
    vif: float = 1.67
    motion_thresh: float = 2.0
    discard_initial_s: float = 0.0
    motion_discards: str = "focus"
    focus_loss_thresh: float = 0.1
    focus_z_thresh: float = 4.0
    nan_thresh: float = 0.33
    peak_th: float | None = None
    min_peak_distance: int = 1
    baseline_source: str = "median"
    localization_baseline: str | None = None
    localization_surround: bool | None = None
    localization_null: str | None = None
    localization_null_draws: int = 1
    localization_null_seed: int = 0
    localization_null_scale: str = "tail"
    localization_variance_floor: bool = True
    localization_score: str = "squared_maxima"
    localization_soft_th: float = 2.0
    localization_peak_th: float | None = None
    localization_sd: bool = True
    f0_unmix: bool = True
    localization_censor: str | None = None
    localization_censor_strength: str | None = None
    localization_censor_u: float | None = None
    localization_censor_wide_u: float | None = None
    localization_censor_level: float = 0.1
    localization_censor_calibration: str = "self"
    localization_censor_thresholds: str = ""
    localization_censor_sharp: float = 0.8
    localization_censor_decay: float = 0.3
    localization_censor_null: bool = True
    localization_censor_scope: str | None = None
    localization_censor_elongation: bool | None = None
    localization_censor_pattern: bool = True
    trial_peaks: bool = True
    inter_trial_alignment: str = "patchwise"
    align_patch_px: int = 1500
    peak_method: str | None = None
    seed_min_rate: float = 2.0
    seed_weak_rate: float = 1.0
    seed_threshold: float = 1.1
    seed_trial_exponent: float = 0.3
    seed_map_merge_px: float = 1.25
    seed_prominence_share: float = 0.1
    seed_second_round_gain: float = 50.0
    seed_max_narrow_share: float = 0.5
    seed_fit: str | None = None
    seed_merge_px: float | None = None
    seed_amplitude_rule: str = "matlab"
    wmf_peak_th: float = 3.0
    wmf_dip: float = 3.0
    wmf_deblend_th: float = 8.0
    photon_scale: Optional[Union[float, str]] = None
    lam: float = 0.9
    lam_z: Optional[float] = None
    lam_shape: str = "gamma"
    lam_level: Optional[str] = None
    law_correlation: float = 2.15
    activity_variance: Optional[str] = None
    phi: float = 0.0
    nmf_iter: int = 2
    min_baseline: float = 0.01
    baseline_mode: str | None = None
    debias_variance: str = "fixed"
    footprint_variance: str | None = None
    baseline_knot_factor: float = 0.5
    baseline_penalty: float = 30.0
    min_kinetic_score: float = 0.2
    min_source_snr: float = 0.0
    min_source_event_rate: float | None = None
    evidence_margin: float | None = 2.0
    spot_link_px: float = 2.5
    spot_split_corr: float = 0.3
    spot_event_test: bool = True
    spot_min_snr: float = 6.0
    spot_min_events: int = 15
    spot_min_power: float = 0.8
    spot_compact_px: float = 0.45
    min_frames: int = 100
    f0_im_trim_s: float | None = 1.0
    user_rois: bool = True
    variance_mode: str = "kernel"
    snr_mode: str = "projected"
    warp_interp: str = "cubic_clamped"
    solver_sd: bool = False
    variance_model: Optional[str] = None
    lam_per_frame: Optional[bool] = None
    lam_center: Optional[str] = None
    lam_skew: Optional[str] = None
    lam_corr_mode: Optional[str] = None
    gain_prior_sd: Optional[float] = None
    gain_fit_mode: Optional[str] = None
    skip_activity_floor: Optional[bool] = None
    gain_full_activity: Optional[bool] = None
    consistent_init: Optional[bool] = None
    ls_mode: Optional[str] = None
    debias_support: Optional[str] = None
    unmixing_matrix: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
    ch2_baseline_mode: Optional[str] = None
    baseline_window_ch2_s: float = 15.0
    ch2_fit_shaft: Optional[bool] = None
    ch2_shared_drift: Optional[bool] = None
    roi_extract: bool = False
    roi_baseline_window_s: float = 15.0
    roi_lam_z: float = 2.0

    def __post_init__(self) -> None:
        """Validate values; reject modes that are not ported.

        Raises
        ------
        ValueError
            If a setting is invalid.
        """
        self._baseline_defaults()
        self._check_photon_scale()
        for name in (
            "analyze_hz",
            "sigma_px",
            "d_xy",
            "tau_s",
            "tau2_s",
            "baseline_window_s",
            "baseline_window_ca_s",
            "denoise_window_s",
            "vif",
            "motion_thresh",
            "focus_loss_thresh",
            "focus_z_thresh",
            "nan_thresh",
            "peak_th",
            "min_baseline",
            "baseline_knot_factor",
        ):
            _positive(name, getattr(self, name))
        for name in (
            "activity_channel",
            "min_peak_distance",
            "nmf_iter",
            "align_patch_px",
            "localization_null_draws",
            "min_frames",
            "valid_kernel",
        ):
            _positive(name, getattr(self, name), integer=True)
        # the footprint's support is centred on the source's pixel
        _odd("valid_kernel", self.valid_kernel)
        for name in (
            "discard_initial_s",
            "lam",
            "lam_z",
            "phi",
            "baseline_penalty",
            "min_kinetic_score",
            "min_source_snr",
            "min_source_event_rate",
            "wmf_peak_th",
            "wmf_dip",
            "localization_soft_th",
        ):
            _nonnegative(name, getattr(self, name))
        if self.wmf_deblend_th != math.inf:
            _nonnegative("wmf_deblend_th", self.wmf_deblend_th)
        object.__setattr__(self, "wmf_peak_th", float(self.wmf_peak_th))
        object.__setattr__(self, "wmf_dip", float(self.wmf_dip))
        object.__setattr__(self, "wmf_deblend_th", float(self.wmf_deblend_th))
        if self.localization_peak_th is not None:
            _positive("localization_peak_th", self.localization_peak_th)
        if self.evidence_margin is not None:
            _nonnegative("evidence_margin", self.evidence_margin)
        self._check_spots()
        for name in (
            "localization_surround",
            "localization_variance_floor",
            "trial_peaks",
            "spot_event_test",
            "user_rois",
            "solver_sd",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        _choice("debias_variance", self.debias_variance, ("fixed", "model"))
        _choice("motion_discards", self.motion_discards, ("focus", "recnegerr"))
        _choice("variance_mode", self.variance_mode, ("freshness", "kernel"))
        _choice("snr_mode", self.snr_mode, ("diagonal", "projected"))
        _choice("lam_shape", self.lam_shape, ("gamma", "normal"))
        _choice(
            "warp_interp",
            self.warp_interp,
            ("linear", "cubic", "cubic_clamped"),
        )
        self._seed_defaults()
        self._check_f0_images()
        self._solver_defaults()
        _choice(
            "inter_trial_alignment",
            self.inter_trial_alignment,
            ("rigid", "affine", "patchwise"),
        )
        if not self.nan_thresh <= 1:
            # a share of missing samples: above 1 pixels without any sample
            # would pass
            raise ValueError("nan_thresh must not be above 1")
        self._check_localization()
        # the stages' own types check the rest
        self.localization_params(80.0)
        self.solver_params()

    def _check_spots(self) -> None:
        """Check the spot annotation's settings.

        Raises
        ------
        ValueError
            If a spot setting is invalid.
        """
        for name in ("spot_link_px", "spot_min_snr", "spot_compact_px"):
            _positive(name, getattr(self, name))
        _positive("spot_min_events", self.spot_min_events, integer=True)
        if self.spot_min_events < 5:
            raise ValueError("spot_min_events must be at least 5 (a cloud's fit)")
        for name in ("spot_split_corr", "spot_min_power"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Real) or not 0 <= v <= 1:
                raise ValueError(f"{name} must lie in [0, 1]")

    def _check_photon_scale(self) -> None:
        """Validate ``photon_scale``: ``'auto'`` or a positive number."""
        if self.photon_scale != "auto":
            _positive("photon_scale", self.photon_scale)
            object.__setattr__(self, "photon_scale", float(self.photon_scale))

    def _baseline_defaults(self) -> None:
        """Fill the settings left at None from baseline_source."""
        _choice("baseline_source", self.baseline_source, ("median", "network"))
        for name, value in BASELINE_SOURCE_DEFAULTS[self.baseline_source].items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)

    def _check_f0_images(self) -> None:
        """Reject an F0 image trim that is not a nonnegative number."""
        if self.f0_im_trim_s is not None:
            _nonnegative("f0_im_trim_s", self.f0_im_trim_s)

    def _seed_defaults(self) -> None:
        """Take the seed fit's defaults from the plan stage (one default).

        Raises
        ------
        ValueError
            If a seeding setting is invalid or inconsistent with the localization's censor.
        """
        from ..extraction.raster.plan import PlanParams
        from ..extraction.raster.seeding import EVENT_METHODS, SEEDING_METHODS

        _choice("peak_method", self.peak_method, SEEDING_METHODS)
        self._strength_defaults()
        _positive("seed_threshold", self.seed_threshold)
        object.__setattr__(self, "seed_threshold", float(self.seed_threshold))
        for name in ("seed_min_rate", "seed_trial_exponent", "seed_map_merge_px"):
            _nonnegative(name, getattr(self, name))
            object.__setattr__(self, name, float(getattr(self, name)))
        weak = self.seed_weak_rate
        if isinstance(weak, bool) or not isinstance(weak, Real) or not weak >= 0:
            raise ValueError("seed_weak_rate must be nonnegative (Infinity: no weak sources)")
        object.__setattr__(self, "seed_weak_rate", float(weak))
        gain = self.seed_second_round_gain
        if isinstance(gain, bool) or not isinstance(gain, Real) or not gain >= 0:
            raise ValueError(
                "seed_second_round_gain must be nonnegative (Infinity: no second round)"
            )
        object.__setattr__(self, "seed_second_round_gain", float(gain))
        share = self.seed_prominence_share
        if isinstance(share, bool) or not isinstance(share, Real) or not 0 < share < 1:
            raise ValueError("seed_prominence_share must be between 0 and 1")
        object.__setattr__(self, "seed_prominence_share", float(share))
        from ..extraction.raster.plan import _check_seed_tests

        _check_seed_tests(self)
        if self.peak_method in EVENT_METHODS and not self.censor_in_plan:
            raise ValueError(
                f"peak_method={self.peak_method!r} seeds from the events that the recording-scope "
                "censor records: set localization_censor to 'narrow', 'wide' or 'both' and "
                "localization_censor_scope='recording'"
            )
        for name in ("seed_fit", "seed_merge_px"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(PlanParams, name))
        _choice("seed_fit", self.seed_fit, ("matlab", "local"))
        _nonnegative("seed_merge_px", self.seed_merge_px)
        _choice(
            "seed_amplitude_rule",
            self.seed_amplitude_rule,
            ("matlab", "pixel"),
        )

    def _strength_defaults(self) -> None:
        """Take the unit of the events' strength from the seeding, and its cuts from the unit.

        Raises
        ------
        ValueError
            If the unit is unknown, or the precision map would get another than its own.
        """
        from ..extraction.raster.event_strength import SCALES

        if self.localization_censor_strength is None:
            # a cut without a unit is in SDs: settings saved before the calibrated strength
            given = self.localization_censor_u, self.localization_censor_wide_u
            new = self.peak_method == "local_background" and given == (None, None)
            unit = "calibrated" if new else "sd"
            object.__setattr__(self, "localization_censor_strength", unit)
        _choice("localization_censor_strength", self.localization_censor_strength, tuple(SCALES))
        if self.peak_method == "precision_map" and self.localization_censor_strength != "sd":
            raise ValueError("peak_method='precision_map' needs localization_censor_strength='sd'")
        scale = SCALES[self.localization_censor_strength]
        for name, value in (
            ("localization_censor_u", scale.cuts[0]),
            ("localization_censor_wide_u", scale.cuts[1]),
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)

    def _solver_defaults(self) -> None:
        """Take the footprint fit's default from the solver, the activity fit's from the penalty.

        The footprint fit's default comes from the solver (one default) and the activity fit's
        variance from the event penalty; the penalty's settings that the solver's type cannot
        check are checked here.

        Raises
        ------
        ValueError
            If a boolean option is not a bool, or ``solver_sd`` is combined with the noise law.
        """
        if self.footprint_variance is None:
            from ..extraction.raster.solver_setup import SolverParams

            object.__setattr__(self, "footprint_variance", SolverParams.footprint_variance)
        _choice("footprint_variance", self.footprint_variance, ("model", "fixed"))
        _choice("lam_level", self.lam_level, ("measured", "law"))
        _positive("law_correlation", self.law_correlation)
        if self.activity_variance is None:
            # the calibrated penalty is read with the variance held
            object.__setattr__(
                self,
                "activity_variance",
                "fixed" if self.lam_z > 0 else "model",
            )
        _choice("activity_variance", self.activity_variance, ("model", "fixed"))
        if self.variance_model is None:
            use_law = self.baseline_source == "network" and not self.solver_sd
            object.__setattr__(self, "variance_model", "law" if use_law else "legacy")
        _choice("variance_model", self.variance_model, ("legacy", "law"))
        _choice("lam_center", self.lam_center, ("median", "quiet"))
        _choice("lam_skew", self.lam_skew, ("empirical", "campbell"))
        _choice("lam_corr_mode", self.lam_corr_mode, ("constant", "footprint"))
        _choice("gain_fit_mode", self.gain_fit_mode, ("qp", "wls"))
        _choice("ls_mode", self.ls_mode, ("ols", "wls"))
        _choice("debias_support", self.debias_support, ("floor", "positive"))
        _choice("ch2_baseline_mode", self.ch2_baseline_mode, ("bspline", "split_freq"))
        _positive("baseline_window_ch2_s", self.baseline_window_ch2_s)
        if not isinstance(self.ch2_fit_shaft, bool):
            raise ValueError(f"ch2_fit_shaft must be a bool, not {self.ch2_fit_shaft!r}")
        if not isinstance(self.ch2_shared_drift, bool):
            raise ValueError(f"ch2_shared_drift must be a bool, not {self.ch2_shared_drift!r}")
        if not isinstance(self.roi_extract, bool):
            raise ValueError(f"roi_extract must be a bool, not {self.roi_extract!r}")
        _positive("roi_baseline_window_s", self.roi_baseline_window_s)
        _nonnegative("roi_lam_z", self.roi_lam_z)
        if self.unmixing_matrix is not None:
            from ..numerics.unmixing import invert_mixing_matrix

            m = np.asarray(self.unmixing_matrix, dtype=np.float64)
            invert_mixing_matrix(m)
            object.__setattr__(
                self,
                "unmixing_matrix",
                ((float(m[0, 0]), float(m[0, 1])), (float(m[1, 0]), float(m[1, 1]))),
            )
        _nonnegative("gain_prior_sd", self.gain_prior_sd)
        object.__setattr__(self, "gain_prior_sd", float(self.gain_prior_sd))
        for bname in (
            "lam_per_frame",
            "skip_activity_floor",
            "gain_full_activity",
            "consistent_init",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise ValueError(f"{bname} must be a bool")
        if self.solver_sd and self.needs_noise_law:
            raise ValueError(
                "solver_sd scales the solver's variance by the network's, "
                "and cannot be combined with lam_level='law' (lam_z > 0) or "
                "variance_model='law': set solver_sd=False, or use "
                "variance_model='legacy' with lam_level='measured' or lam_z=0"
            )

    def _check_localization(self) -> None:
        """Check the localization options that their type cannot do.

        Raises
        ------
        ValueError
            If a localization option is invalid.
        """
        _choice(
            "localization_baseline",
            self.localization_baseline,
            ("median", "network"),
        )
        if not isinstance(self.localization_sd, bool):
            raise ValueError("localization_sd must be a bool")
        if not isinstance(self.f0_unmix, bool):
            raise ValueError("f0_unmix must be a bool")
        if not self.localization_variance_floor and self.localization_baseline != "network":
            # localization needs an external baseline without the floor
            raise ValueError(
                "localization_variance_floor=False needs localization_baseline='network'"
            )
        seed = self.localization_null_seed
        if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
            raise ValueError("localization_null_seed must be a nonnegative integer")
        self._check_censor()

    def _censor_stage_settings(self, stage: str, out: dict) -> None:
        """Update a stage's settings (``out``) with the censor's part.

        In the recording scope its plan-only fields leave the localize stage's settings (that
        localization only records) and the censor's fields enter the plan stage's; the
        thresholds file's contents where it is read.
        """
        if stage == "localize" and self.censor_in_plan:
            for n in _CENSOR_PLAN_ONLY:
                out.pop(n, None)
        if stage == "plan" and self.censor_in_plan:
            out.update({
                n: getattr(self, n)
                for n in _STAGE_FIELDS_ADDED["localize"]
                if n.startswith("localization_censor")
            })
            if self.localization_censor_strength == "sd":
                # as in the plans made before the other unit
                out.pop("localization_censor_strength", None)
            if self._censor_uses_model():
                # the model's thresholds also follow the sensor's decay and
                # the surround, which the plan otherwise sees only through
                # the localization files' hashes (a staged silo-plan with
                # other values would reuse or overwrite the plan)
                out["tau_s"] = self.tau_s
                out["localization_surround"] = self.localization_surround
        if stage in ("localize", "plan") and self._censor_reads_file():
            if (stage == "localize") != self.censor_in_plan:
                # by its contents, so that editing it in place redoes them
                out["localization_censor_thresholds_sha256"] = _sha256_file(
                    self.localization_censor_thresholds
                )

    @property
    def censor_in_plan(self) -> bool:
        """Whether the plan stage decides the localization's censor (the recording scope)."""
        return (
            self.localization_censor not in ("none", "record")
            and self.localization_censor_scope == "recording"
        )

    def _censor_uses_model(self) -> bool:
        """Return whether the localization's wide rule takes its thresholds from the model.

        Returns
        -------
        bool
            True with the wide rule and ``localization_censor_calibration='model'`` (the
            point-event model).
        """
        return (
            self.localization_censor in ("wide", "both")
            and self.localization_censor_calibration == "model"
        )

    def _censor_reads_file(self) -> bool:
        """Return whether the localization's wide rule reads its thresholds from a file.

        Returns
        -------
        bool
            True with the wide rule and ``localization_censor_calibration='file'``
            (``localization_censor_thresholds``).
        """
        return (
            self.localization_censor in ("wide", "both")
            and self.localization_censor_calibration == "file"
        )

    def _check_censor(self) -> None:
        """Check the localization's shape censor settings.

        The rest are made by ``RasterLocalizationParams`` when a stage uses them.

        Raises
        ------
        ValueError
            If a censor setting is not one of its choices or a flag is not a bool.
        """
        from ..extraction.raster.localization import (
            _CENSOR_CALIBRATIONS,
            _CENSOR_RULES,
            _CENSOR_SCOPES,
        )

        _choice("localization_censor", self.localization_censor, _CENSOR_RULES)
        _choice(
            "localization_censor_calibration",
            self.localization_censor_calibration,
            _CENSOR_CALIBRATIONS,
        )
        _choice(
            "localization_censor_scope",
            self.localization_censor_scope,
            _CENSOR_SCOPES,
        )
        for name in (
            "localization_censor_null",
            "localization_censor_elongation",
            "localization_censor_pattern",
        ):
            # text such as 'False' (from --set, not JSON) would read as true
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if self.localization_censor != "none":
            self.localization_params(80.0)  # the remaining checks

    @property
    def uses_noise_law(self) -> bool:
        """Whether the solver's penalty uses the network's noise law.

        True when ``lam_z`` is above 0 and ``lam_level='law'``.
        """
        return self.lam_z > 0 and self.lam_level == "law"

    @property
    def needs_noise_law(self) -> bool:
        """Whether extraction needs the trial's noise-law fit.

        Either for the calibrated penalty or for ``variance_model='law'``.
        """
        return self.uses_noise_law or self.variance_model == "law"

    @property
    def evidence_test(self) -> bool:
        """Whether the evidence test runs.

        True when min_source_snr or min_source_event_rate is above 0.
        """
        return self.min_source_snr > 0 or self.min_source_event_rate > 0

    @property
    def evidence_judge_below(self) -> float | None:
        """Seed height below which the evidence test judges a source.

        The height is peak_th + evidence_margin; None judges every source: without
        a margin, or with another method than the Gaussian peaks (its seeds do not come
        from the activity image's threshold).
        """
        if self.evidence_margin is None or self.peak_method != "getactimpeaks":
            return None
        return float(self.peak_th) + float(self.evidence_margin)

    @property
    def sel_radius(self) -> int:
        """Radius of a source's selected pixels (selRadius)."""
        return math.ceil(2 * self.d_xy)

    def plan_params(self) -> PlanParams:
        """Return the plan stage's parameters.

        Returns
        -------
        PlanParams
            The parameters (:class:`~giant_python.extraction.raster.plan.PlanParams`).
        """
        from ..extraction.raster.plan import PlanParams

        return PlanParams(
            nan_thresh=self.nan_thresh,
            inter_trial_alignment=self.inter_trial_alignment,
            align_patch_px=float(self.align_patch_px),
            peak_method=self.peak_method,
            seed_min_rate=self.seed_min_rate,
            seed_weak_rate=self.seed_weak_rate,
            seed_threshold=self.seed_threshold,
            seed_trial_exponent=self.seed_trial_exponent,
            seed_map_merge_px=self.seed_map_merge_px,
            seed_prominence_share=self.seed_prominence_share,
            seed_second_round_gain=self.seed_second_round_gain,
            seed_max_narrow_share=self.seed_max_narrow_share,
            wmf_peak_th=self.wmf_peak_th,
            wmf_dip=self.wmf_dip,
            wmf_deblend_th=self.wmf_deblend_th,
            seed_fit=self.seed_fit,
            seed_merge_px=self.seed_merge_px,
            peak_th=self.peak_th,
            seed_amplitude_rule=self.seed_amplitude_rule,
            min_peak_distance=self.min_peak_distance,
            d_xy=self.d_xy,
            sigma_px=self.sigma_px,
            valid_kernel=self.valid_kernel,
            warp_interp=self.warp_interp,
        )

    @property
    def _resolved_photon_scale(self) -> Optional[float]:
        """Float photon scale, or ``None`` when ``'auto'``."""
        if self.photon_scale == "auto":
            return None
        return float(self.photon_scale)

    def load_params(self) -> TrialLoadParams:
        """Return the trial loader's parameters.

        Returns
        -------
        TrialLoadParams
            The parameters
            (:class:`~giant_python.extraction.raster.trial_data.TrialLoadParams`).
        """
        from ..extraction.raster.trial_data import TrialLoadParams

        return TrialLoadParams(
            analyze_hz=self.analyze_hz,
            activity_channel=self.activity_channel,
            photon_scale=self._resolved_photon_scale,
            baseline_window_s=self.baseline_window_s,
            nan_thresh=self.nan_thresh,
            variance_mode=self.variance_mode,
            unmixing_matrix=_effective_roi_unmixing(self.unmixing_matrix),
            roi_extract=bool(self.roi_extract),
            roi_baseline_window_s=float(self.roi_baseline_window_s),
            roi_tau_s=float(self.tau_s),
            roi_tau2_s=float(self.tau2_s),
            roi_lam_z=float(self.roi_lam_z),
        )

    def solver_params(self) -> SolverParams:
        """Return the subproblem solver's parameters.

        Returns
        -------
        SolverParams
            The parameters
            (:class:`~giant_python.extraction.raster.solver_setup.SolverParams`).
        """
        from ..extraction.raster.solver_setup import SolverParams

        return SolverParams(
            analyze_hz=self.analyze_hz,
            tau_s=self.tau_s,
            tau2_s=self.tau2_s,
            sigma_px=self.sigma_px,
            sel_radius=self.sel_radius,
            baseline_window_s=self.baseline_window_s,
            denoise_window_s=self.denoise_window_s,
            min_baseline=self.min_baseline,
            lam=self.lam,
            lam_z=self.lam_z,
            lam_shape=self.lam_shape,
            lam_level=self.lam_level,
            law_correlation=self.law_correlation,
            activity_variance=self.activity_variance,
            phi=self.phi,
            nmf_iter=self.nmf_iter,
            photon_scale=self._resolved_photon_scale,
            debias_variance=self.debias_variance,
            footprint_variance=self.footprint_variance,
            baseline_knot_factor=self.baseline_knot_factor,
            baseline_penalty=self.baseline_penalty,
            baseline_mode=self.baseline_mode,
            valid_kernel=self.valid_kernel,
            snr_mode=self.snr_mode,
            variance_model=self.variance_model,
            lam_per_frame=self.lam_per_frame,
            lam_center=self.lam_center,
            lam_skew=self.lam_skew,
            lam_corr_mode=self.lam_corr_mode,
            gain_prior_sd=self.gain_prior_sd,
            gain_fit_mode=self.gain_fit_mode,
            skip_activity_floor=self.skip_activity_floor,
            gain_full_activity=self.gain_full_activity,
            consistent_init=self.consistent_init,
            ls_mode=self.ls_mode,
            debias_support=self.debias_support,
            unmixing_matrix=self.unmixing_matrix,
            ch2_baseline_mode=self.ch2_baseline_mode,
            baseline_window_ch2_s=self.baseline_window_ch2_s,
            ch2_fit_shaft=self.ch2_fit_shaft,
            ch2_shared_drift=self.ch2_shared_drift,
        )

    @property
    def needs_network_baseline(self) -> bool:
        """Whether a stage of the run reads the network's baselines.

        That is localization, or the solver's baseline mode.
        """
        return self.localization_baseline == "network" or self.baseline_mode != "fit"

    def bleedthrough_slope(self) -> float:
        """Return the other channel's bleed-through into the activity channel, per its own signal.

        The unmixing_matrix's rows are the channels (the activity channel
        first) and its columns the indicators, so this is the second
        indicator's share in the activity channel over its share in its own.

        Returns
        -------
        float
            The slope; 0 without a matrix (or with the identity), and for a
            matrix whose second indicator does not show in its own channel
            (a zero lower-right entry): that channel then does not say how
            much of it bleeds through.
        """
        m = _effective_roi_unmixing(self.unmixing_matrix)
        if m is None or float(m[1][1]) == 0.0:
            return 0.0
        return float(m[0][1]) / float(m[1][1])

    def focus_rule(self) -> FocusRule | None:
        """Return the focal-shift discards' thresholds, or None for recNegErr's rule.

        Returns
        -------
        FocusRule or None
            With motion_discards 'focus', its thresholds.
        """
        if self.motion_discards != "focus":
            return None
        from ..extraction.raster.discards import FocusRule

        return FocusRule(float(self.focus_loss_thresh), float(self.focus_z_thresh))

    def _discard_settings(self) -> dict:
        """Return the discard rule's settings that differ from MATLAB's rule.

        Returns
        -------
        dict
            motion_discards and the focal-shift thresholds, or nothing for
            recNegErr's rule.
        """
        if self.motion_discards != "focus":
            return {}
        return {
            "motion_discards": self.motion_discards,
            "focus_loss_thresh": self.focus_loss_thresh,
            "focus_z_thresh": self.focus_z_thresh,
        }

    def localization_params(self, align_hz: float) -> RasterLocalizationParams:
        """Return the per-trial localization's parameters.

        Parameters
        ----------
        align_hz : float
            Frame rate of the registered movies (from the alignment files).

        Returns
        -------
        RasterLocalizationParams
            The parameters
            (a :class:`~giant_python.extraction.raster.localization.RasterLocalizationParams`).
        """
        from ..extraction.raster.localization import RasterLocalizationParams

        th = self.localization_peak_th
        return RasterLocalizationParams(
            align_hz=float(align_hz),
            tau_s=self.tau_s,
            sigma_px=self.sigma_px,
            baseline_window_s=self.baseline_window_s,
            denoise_window_s=self.denoise_window_s,
            vif=self.vif,
            peak_th=self.peak_th if th is None else th,
            min_peak_distance=self.min_peak_distance,
            nan_thresh=self.nan_thresh,
            surround=self.localization_surround,
            null=self.localization_null,
            null_draws=self.localization_null_draws,
            null_seed=self.localization_null_seed,
            null_scale=self.localization_null_scale,
            variance_floor=self.localization_variance_floor,
            score=self.localization_score,
            soft_th=self.localization_soft_th,
            use_baseline_sd=self.localization_sd,
            censor=self.localization_censor,
            censor_strength=self.localization_censor_strength,
            censor_u=float(self.localization_censor_u),
            censor_wide_u=float(self.localization_censor_wide_u),
            censor_level=float(self.localization_censor_level),
            censor_calibration=self.localization_censor_calibration,
            censor_thresholds=self.localization_censor_thresholds,
            censor_sharp=float(self.localization_censor_sharp),
            censor_decay=float(self.localization_censor_decay),
            censor_null=self.localization_censor_null,
            censor_scope=self.localization_censor_scope,
            censor_elongation=self.localization_censor_elongation,
            censor_pattern=self.localization_censor_pattern,
        )

    def stage_settings(self, stage: str) -> dict:
        """Return the settings one stage's outputs depend on.

        Each stage records a hash of these (with its inputs' identities),
        so that a rerun keeps outputs made with the same settings.

        Parameters
        ----------
        stage : {'localize', 'plan', 'prepare', 'solve', 'collect'}

        Returns
        -------
        dict
            Field names and values (JSON types).
        """
        _choice("stage", stage, _SILO_STAGES)
        out = {n: getattr(self, n) for n in _STAGE_FIELDS[stage]}
        # fields added later count only when they differ from the value
        # that reproduces what the stage did before they existed, so
        # outputs made then stay current exactly when they still apply
        for n, before in _STAGE_FIELDS_ADDED.get(stage, {}).items():
            if getattr(self, n) != before:
                out[n] = getattr(self, n)
        if stage == "localize":
            # recNegErr's rule keeps the hashes of outputs made before
            out.update(self._discard_settings())
        if stage == "prepare" and _effective_roi_unmixing(self.unmixing_matrix) is not None:
            out["unmixing_matrix"] = self.unmixing_matrix
        if stage == "prepare" and self.roi_extract:
            out["tau_s"] = self.tau_s
            out["tau2_s"] = self.tau2_s
        if stage == "plan" and self.peak_method == "local_background":
            out["seed_min_rate"] = self.seed_min_rate
            # without weak sources the seeds, and the hash, are those of the plans made before
            if self.seed_weak_rate < self.seed_min_rate:
                out["seed_weak_rate"] = self.seed_weak_rate
            out["seed_max_narrow_share"] = self.seed_max_narrow_share
        if stage == "plan" and self.peak_method == "precision_map":
            out["seed_threshold"] = self.seed_threshold
            # the second round replaced the shoulder test (2026-12-23): every plan made before
            # seeded otherwise, whatever this value, so it always counts
            out["seed_second_round_gain"] = self.seed_second_round_gain
            # settings exposed later count only when they differ from the constants
            # that seeded plans made before them
            for n, before in _PRECISION_MAP_ADDED.items():
                if getattr(self, n) != before:
                    out[n] = getattr(self, n)
        if stage == "plan" and self.peak_method == "wmf":
            out.update(
                wmf_peak_th=self.wmf_peak_th,
                wmf_dip=self.wmf_dip,
                wmf_deblend_th=self.wmf_deblend_th,
            )
        self._censor_stage_settings(stage, out)
        if stage == "localize" and self.localization_baseline == "network":
            # before /sd was wired in, network localization behaved as
            # localization_sd=False; median localization never reads /sd
            if self.localization_sd:
                out["localization_sd"] = True
        if stage == "prepare" and self.baseline_mode != "fit":
            out.update(self._network_prepare_settings())
        if stage == "solve":
            self._add_solve_stage_extras(out)
        if stage == "collect" and self.evidence_test:
            # which sources the evidence test judges (an option added
            # with it; without the test it changes nothing)
            out["evidence_margin"] = self.evidence_margin
        return out

    def _add_solve_stage_extras(self, out: dict) -> None:
        """Conditional solve settings counted only when in effect."""
        if self.lam_z > 0 and self.lam_center != "median":
            out["lam_center"] = self.lam_center
        if self.uses_noise_law:
            out["lam_level"] = "law"
            out["law_correlation"] = self.law_correlation
            if self.lam_skew != "empirical":
                out["lam_skew"] = self.lam_skew
            if self.lam_corr_mode != "constant":
                out["lam_corr_mode"] = self.lam_corr_mode
        if self.baseline_mode in ("gain", "gain_shared"):
            if self.gain_prior_sd != 0.0:
                out["gain_prior_sd"] = self.gain_prior_sd
            if self.gain_fit_mode != "qp":
                out["gain_fit_mode"] = self.gain_fit_mode

    def _network_prepare_settings(self) -> dict:
        """Return the prepare stage's settings of mapping the network's baseline.

        The settings are those of mapping the network's baseline (with a solver mode that reads
        it), each counted only where it changes the containers.

        Returns
        -------
        dict
            The settings that differ from their defaults, by name.
        """
        out = {}
        if self.warp_interp != "linear":
            out["warp_interp"] = self.warp_interp
        if self.solver_sd or self.needs_noise_law:
            # both average the network's variance over the frames the
            # trial keeps
            out["motion_thresh"] = self.motion_thresh
            out["discard_initial_s"] = self.discard_initial_s
            out.update(self._discard_settings())
        if self.solver_sd:
            out["solver_sd"] = True
        if self.variance_model == "law":
            out["variance_model"] = "law"
        if self.uses_noise_law:
            # the container holds the noise law's slope
            out["lam_level"] = "law"
        return out

    def to_matlab(
        self,
        num_channels: int,
        align_hz: float,
        n_workers: int = 1,
        start_time: str = "",
        end_time: str = "",
        save_subproblems_dir: str = "",
        photon_scale: Optional[float] = None,
    ) -> dict:
        """Return the params struct that GIAnT-MATLAB's SILo saves.

        Names, values and classes as in experiment_summary.h5's
        /params (and the trial table's
        source_extraction/analysis_params), including the fields that
        SILo and setParamsExtractTrial derive (filters, kernels,
        windows in frames). Numbers are doubles, logicals ``np.bool_``
        (saved as int8), strings str; arrays are in MATLAB's
        orientation. A setting without a MATLAB name is added (in
        camelCase) when it differs from MATLAB's algorithm, so that a run
        with MATLAB's algorithm has MATLAB's fields exactly. With the
        defaults that is footprintVariance alone while the solver's
        default is 'fixed'. validKernel is MATLAB's own field and
        has the run's size (5 x 5 by default; MATLAB's is 3 x 3).

        Parameters
        ----------
        num_channels : int
            Channels of the recording (numChannels).
        align_hz : float
            Frame rate of the registered movies (alignHz).
        n_workers : int
            nWorkers (recorded).
        start_time, end_time : str
            startTime and endTime (ISO 8601 with milliseconds and
            the UTC offset, as MATLAB writes them).
        save_subproblems_dir : str
            saveSubproblemsDir.

        Returns
        -------
        dict
        """
        sp = self.solver_params()
        ps_val = (
            float(photon_scale)
            if photon_scale is not None
            else (float("nan") if self.photon_scale == "auto" else float(self.photon_scale))
        )
        out = {
            "isSLAP2": np.bool_(True),
            "includeIntegrationROIs": np.bool_(False),
            "sigma_px": float(self.sigma_px),
            "nmfIter": float(self.nmf_iter),
            "dXY": float(self.d_xy),
            "photonScale": ps_val,
            "lambda": float(self.lam),
            "phi": float(self.phi),
            "debiasVariance": self.debias_variance,
            "denoiseWindow_s": float(self.denoise_window_s),
            "baselineWindow_Glu_s": float(self.baseline_window_s),
            "baselineWindow_Ca_s": float(self.baseline_window_ca_s),
            "activityChannel": float(self.activity_channel),
            "tau_s": float(self.tau_s),
            "tau2_s": float(self.tau2_s),
            "VIF": float(self.vif),
            "peakMethod": self.peak_method,
            "peakth": float(self.peak_th),
            "minPeakDistance": float(self.min_peak_distance),
            "interTrialAlignment": self.inter_trial_alignment,
            "alignPatchPx": float(self.align_patch_px),
            "wmfPeakth": float(self.wmf_peak_th),
            "wmfDip": float(self.wmf_dip),
            "wmfDeblendth": float(self.wmf_deblend_th),
            "minKineticScore": float(self.min_kinetic_score),
            "nWorkers": float(n_workers),
            "drawUserRois": np.bool_(self.user_rois),
            "allowAnnotationGUI": np.bool_(False),
            "motionThresh": float(self.motion_thresh),
            "analyzeHz": float(self.analyze_hz),
            "nanThresh": float(self.nan_thresh),
            "discardInitial_s": float(self.discard_initial_s),
            "saveSubproblemsDir": save_subproblems_dir,
            "minBaseline": float(self.min_baseline),
            "startTime": start_time,
            "endTime": end_time,
            "numChannels": float(num_channels),
            "alignHz": float(align_hz),
            "selRadius": float(self.sel_radius),
            "tau_full": float(sp.tau_frames),
            "tau2_samps": float(sp.tau2_frames),
            "baselineWindow_samps": float(sp.baseline_window),
            "denoiseWindow_samps": float(self.denoise_window_s * self.analyze_hz),
            "k": np.asarray(sp.k, dtype=np.float64),
            "k2": np.asarray(sp.k2, dtype=np.float64),
            "Hfilter": np.asarray(sp.hfilter, dtype=np.float64),
            # MATLAB's Bfilter is size x size x 3
            "Bfilter": np.ascontiguousarray(sp.bfilter.transpose(1, 2, 0)),
            # MATLAB's name; MATLAB itself always has 3 x 3
            "validKernel": np.ones((self.valid_kernel, self.valid_kernel), dtype=np.bool_),
        }
        if self.evidence_test:
            margin = self.evidence_margin
            out["evidenceMargin"] = float(np.inf if margin is None else margin)
        if self.photon_scale == "auto":
            out["photonScaleMode"] = "auto"
        for name, (key, matlab) in _PYTHON_ONLY.items():
            value = getattr(self, name)
            if value == matlab or not self._in_effect(name):
                continue
            if isinstance(value, bool):
                out[key] = np.bool_(value)
            elif isinstance(value, str):
                out[key] = value
            elif isinstance(value, (tuple, list, np.ndarray)):
                out[key] = np.asarray(value, dtype=np.float64)
            else:
                out[key] = float(value)
        return out

    def _in_effect(self, name: str) -> bool:
        """Whether a setting changes the algorithm.

        Returns
        -------
        bool
            True when the setting ``name`` has an effect with the current parameters.
        """
        if name in ("lam_level", "lam_center"):
            return self.lam_z > 0
        if name in ("law_correlation", "lam_skew", "lam_corr_mode"):
            return self.uses_noise_law
        if name in ("gain_prior_sd", "gain_fit_mode"):
            return self.baseline_mode in ("gain", "gain_shared")
        if name in ("seed_min_rate", "seed_weak_rate"):
            return self.peak_method == "local_background"
        if name == "seed_max_narrow_share":
            return self.peak_method in ("precision_map", "local_background")
        if name in PRECISION_MAP_SETTINGS:
            return self.peak_method == "precision_map"
        if name in ("focus_loss_thresh", "focus_z_thresh"):
            return self.motion_discards == "focus"
        if name == "f0_unmix":
            return self.needs_network_baseline and self.bleedthrough_slope() != 0.0
        return True


#: The settings that only the precision map's seeding uses (``peak_method='precision_map'``).
PRECISION_MAP_SETTINGS = (
    "seed_threshold",
    "seed_trial_exponent",
    "seed_second_round_gain",
    "seed_map_merge_px",
    "seed_prominence_share",
)

# the precision map's settings exposed after its plans were first written, and the value of
# the constant that seeded those plans (see SiloParams.stage_settings)
_PRECISION_MAP_ADDED = {
    "seed_trial_exponent": 0.3,
    "seed_map_merge_px": 1.25,
    "seed_prominence_share": 0.1,
    "seed_max_narrow_share": 1.0,
}

# the censor's settings that only the plan uses in the recording scope
_CENSOR_PLAN_ONLY = (
    "localization_censor_level",
    "localization_censor_calibration",
    "localization_censor_thresholds",
    "localization_censor_sharp",
    "localization_censor_decay",
    "localization_censor_null",
    "localization_censor_elongation",
    "localization_censor_pattern",
)


def _sha256_file(path: str | Path) -> str:
    """Return the SHA-256 of a file's contents.

    Parameters
    ----------
    path : str or Path
        The file.

    Returns
    -------
    str
        The digest in hex.
    """
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_STAGE_FIELDS = {
    "localize": (
        "activity_channel",
        "tau_s",
        "sigma_px",
        "baseline_window_s",
        "denoise_window_s",
        "vif",
        "motion_thresh",
        "discard_initial_s",
        "nan_thresh",
        "peak_th",
        "min_peak_distance",
        "localization_baseline",
        "localization_surround",
        "localization_null",
        "localization_null_draws",
        "localization_null_seed",
        "localization_null_scale",
        "localization_variance_floor",
        "localization_score",
        "localization_soft_th",
        "localization_peak_th",
        "trial_peaks",
    ),
    "plan": (
        "nan_thresh",
        "inter_trial_alignment",
        "peak_method",
        "peak_th",
        "min_peak_distance",
        "d_xy",
        "sigma_px",
        "user_rois",
    ),
    "prepare": (
        "analyze_hz",
        "activity_channel",
        "photon_scale",
        "baseline_window_s",
        "nan_thresh",
    ),
    "solve": (
        "analyze_hz",
        "tau_s",
        "tau2_s",
        "sigma_px",
        "d_xy",
        "baseline_window_s",
        "denoise_window_s",
        "min_baseline",
        "lam",
        "phi",
        "nmf_iter",
        "photon_scale",
        "debias_variance",
        "footprint_variance",
        "baseline_knot_factor",
        "baseline_penalty",
        "min_frames",
    ),
    "collect": (
        "analyze_hz",
        "activity_channel",
        "tau_s",
        "tau2_s",
        "min_kinetic_score",
    ),
}

# settings without a MATLAB name: their names in the saved params, and the
# value that is MATLAB's algorithm
# stage fields added after the stage files' first version, and the value
# that reproduces what the stage did before (see SiloParams.stage_settings)
_STAGE_FIELDS_ADDED = {
    "localize": {
        "seed_fit": "matlab",
        "seed_merge_px": 0.0,
        "localization_censor": "none",
        "localization_censor_strength": "sd",
        "localization_censor_u": 6.0,
        "localization_censor_wide_u": 8.0,
        "localization_censor_level": 0.1,
        "localization_censor_calibration": "self",
        "localization_censor_thresholds": "",
        "localization_censor_sharp": 0.8,
        "localization_censor_decay": 0.3,
        "localization_censor_null": True,
        "localization_censor_scope": "trial",
        "localization_censor_elongation": False,
        "localization_censor_pattern": True,
    },
    "plan": {
        "seed_fit": "matlab",
        "seed_merge_px": 0.0,
        "seed_amplitude_rule": "matlab",
        "align_patch_px": 1500,
        # each stage after localization checks the source of the stage
        # before it, so changing only the source redoes them
        "baseline_source": "median",
        # the zones that group sources
        "valid_kernel": 3,
        "warp_interp": "linear",
    },
    "prepare": {
        "baseline_source": "median",
        "variance_mode": "freshness",
        "consistent_init": False,
        "roi_extract": False,
        "roi_baseline_window_s": 15.0,
        "roi_lam_z": 2.0,
    },
    "solve": {
        "baseline_mode": "fit",
        "valid_kernel": 3,
        # per-trial F0 images (results files without them stay current
        # for runs that do not make them)
        "f0_im_trim_s": None,
        "snr_mode": "diagonal",
        # the calibrated event penalty and the activity fit's variance
        "lam_z": 0.0,
        "lam_shape": "gamma",
        "activity_variance": "model",
        "variance_model": "legacy",
        "lam_per_frame": False,
        "skip_activity_floor": False,
        "gain_full_activity": False,
        "consistent_init": False,
        "ls_mode": "ols",
        "debias_support": "floor",
        "unmixing_matrix": None,
        "ch2_baseline_mode": "split_freq",
        "baseline_window_ch2_s": 15.0,
        "ch2_fit_shaft": False,
        "ch2_shared_drift": False,
    },
    "collect": {"min_source_snr": 0.0, "min_source_event_rate": 0.0},
}

# the settings that SiloParams.baseline_source sets, per source (see the
# class docstring)
BASELINE_SOURCE_DEFAULTS = {
    "median": {
        "photon_scale": 25.0,
        "localization_baseline": "median",
        "localization_surround": True,
        "localization_null": "none",
        "localization_censor": "none",
        "localization_censor_scope": "trial",
        "localization_censor_elongation": False,
        "peak_method": "getactimpeaks",
        "peak_th": 3.0,
        "min_source_event_rate": 0.0,
        "baseline_mode": "fit",
        "lam_z": 0.0,
        "lam_level": "measured",
        "lam_per_frame": False,
        "lam_center": "median",
        "lam_skew": "empirical",
        "lam_corr_mode": "constant",
        "gain_prior_sd": 0.0,
        "gain_fit_mode": "qp",
        "skip_activity_floor": False,
        "gain_full_activity": False,
        "consistent_init": False,
        "ls_mode": "ols",
        "debias_support": "floor",
        "ch2_baseline_mode": "split_freq",
        "ch2_fit_shaft": False,
        "ch2_shared_drift": False,
    },
    "network": {
        "photon_scale": "auto",
        "localization_baseline": "network",
        "localization_surround": False,
        "localization_null": "bootstrap",
        # the seeding above the local background (2026-12-24) and the censor whose recorded
        # events it seeds from (2026-12-11, with the precision map's seeding)
        "localization_censor": "both",
        "localization_censor_scope": "recording",
        "localization_censor_elongation": True,
        "peak_method": "local_background",
        "peak_th": 3.0,
        # off: the seeding tests each source's evidence itself; 2 with the Gaussian seeding
        # until 2026-12-11
        "min_source_event_rate": 0.0,
        "baseline_mode": "gain",
        # the calibrated penalty with the network's noise law (2026-12-05)
        "lam_z": 1.5,
        "lam_level": "law",
        "lam_per_frame": True,
        "lam_center": "quiet",
        "lam_skew": "campbell",
        "lam_corr_mode": "footprint",
        "gain_prior_sd": 0.25,
        "gain_fit_mode": "qp",
        "skip_activity_floor": True,
        # the gain and footprint steps fit the whole activity (2026-12-17):
        # with the activity above one noise SD only, the gain took in the rest
        # of every event
        "gain_full_activity": True,
        "consistent_init": True,
        "ls_mode": "wls",
        "debias_support": "positive",
        "ch2_baseline_mode": "bspline",
        "ch2_fit_shaft": True,
        "ch2_shared_drift": True,
    },
}


_PYTHON_ONLY = {
    "footprint_variance": ("footprintVariance", "model"),
    "motion_discards": ("motionDiscards", "recnegerr"),
    "focus_loss_thresh": ("focusLossThresh", None),
    "focus_z_thresh": ("focusZThresh", None),
    "localization_baseline": ("localizationBaseline", "median"),
    "localization_surround": ("localizationSurround", True),
    "localization_null": ("localizationNull", "none"),
    "localization_null_draws": ("localizationNullDraws", 1),
    "localization_null_seed": ("localizationNullSeed", 0),
    "localization_null_scale": ("localizationNullScale", "tail"),
    "localization_variance_floor": ("localizationVarianceFloor", True),
    "localization_score": ("localizationScore", "squared_maxima"),
    "localization_soft_th": ("localizationSoftTh", 2.0),
    "localization_peak_th": ("localizationPeakth", None),
    "localization_sd": ("localizationSd", True),
    "f0_unmix": ("f0Unmix", None),
    "trial_peaks": ("trialPeaks", True),
    "baseline_knot_factor": ("baselineKnotFactor", 0.5),
    "baseline_penalty": ("baselinePenalty", 30.0),
    "min_frames": ("minFrames", 100),
    "seed_fit": ("seedFit", "matlab"),
    "seed_merge_px": ("seedMergePx", 0.0),
    "localization_censor": ("localizationCensor", "none"),
    "localization_censor_strength": ("localizationCensorStrength", "sd"),
    "localization_censor_u": ("localizationCensorU", 6.0),
    "localization_censor_wide_u": ("localizationCensorWideU", 8.0),
    "localization_censor_level": ("localizationCensorLevel", 0.1),
    "localization_censor_calibration": (
        "localizationCensorCalibration",
        "self",
    ),
    "localization_censor_thresholds": ("localizationCensorThresholds", ""),
    "localization_censor_sharp": ("localizationCensorSharp", 0.8),
    "localization_censor_decay": ("localizationCensorDecay", 0.3),
    "localization_censor_null": ("localizationCensorNull", True),
    "localization_censor_scope": ("localizationCensorScope", "trial"),
    "localization_censor_elongation": ("localizationCensorElongation", False),
    "localization_censor_pattern": ("localizationCensorPattern", True),
    "min_source_snr": ("minSourceSNR", 0.0),
    "min_source_event_rate": ("minSourceEventRate", 0.0),
    "seed_amplitude_rule": ("seedAmplitudeRule", "matlab"),
    "seed_min_rate": ("seedMinRate", None),
    "seed_weak_rate": ("seedWeakRate", None),
    "seed_threshold": ("seedThreshold", None),
    "seed_trial_exponent": ("seedTrialExponent", None),
    "seed_second_round_gain": ("seedSecondRoundGain", None),
    "seed_map_merge_px": ("seedMapMergePx", None),
    "seed_prominence_share": ("seedProminenceShare", None),
    "seed_max_narrow_share": ("seedMaxNarrowShare", None),
    "baseline_source": ("baselineSource", "median"),
    "baseline_mode": ("baselineMode", "fit"),
    "f0_im_trim_s": ("F0imTrim_s", None),
    "variance_mode": ("varianceMode", "freshness"),
    "snr_mode": ("snrMode", "diagonal"),
    "warp_interp": ("warpInterp", "linear"),
    "solver_sd": ("solverSd", False),
    "lam_z": ("lamZ", 0.0),
    "lam_shape": ("lamShape", "gamma"),
    "activity_variance": ("activityVariance", "model"),
    "variance_model": ("varianceModel", "legacy"),
    "skip_activity_floor": ("skipActivityFloor", False),
    "gain_full_activity": ("gainFullActivity", False),
    "consistent_init": ("consistentInit", False),
    "ls_mode": ("lsMode", "ols"),
    "debias_support": ("debiasSupport", "floor"),
    "unmixing_matrix": ("unmixingMatrix", None),
    "ch2_baseline_mode": ("ch2BaselineMode", "split_freq"),
    "baseline_window_ch2_s": ("baselineWindowCh2_s", 15.0),
    "ch2_fit_shaft": ("ch2FitShaft", False),
    "ch2_shared_drift": ("ch2SharedDrift", False),
    "roi_extract": ("roiExtract", False),
    "roi_baseline_window_s": ("roiBaselineWindow_s", 15.0),
    "roi_lam_z": ("roiLamZ", 2.0),
    # recorded only where they change the penalty or gain fit (_in_effect)
    "lam_level": ("lamLevel", "measured"),
    "law_correlation": ("lawCorrelation", 2.15),
    "lam_per_frame": ("lamPerFrame", False),
    "lam_center": ("lamCenter", "median"),
    "lam_skew": ("lamSkew", "empirical"),
    "lam_corr_mode": ("lamCorrMode", "constant"),
    "gain_prior_sd": ("gainPriorSd", 0.0),
    "gain_fit_mode": ("gainFitMode", "qp"),
}


_DEVICE = re.compile(r"cpu|cuda(:\d+)?")


@dataclass
class SiloExecution:
    """How SILo runs on one machine; never changes the results.

    Attributes
    ----------
    workers : int
        Processes that localize trials at once (each holds one registered
        trial in memory: a few GB for a 30-s SLAP2 trial). 1 also keeps
        the plan stage in this process, without child processes; with
        more, silo.run_silo plans each path in a process of its own and
        silo.plan plans the paths in up to this many processes (one
        path: in this one), and each path's patchwise alignment refits
        its trials in up to 8 more (silo.refine_workers; for a single
        path planned by silo.plan only with its
        workers_from_here, which giant silo-plan sets).
    solver_workers : int
        Processes that solve subproblems at once.
    solver_threads : int
        Threads of each solver process (OMP_NUM_THREADS and torch's);
        with several processes, 4 to 8 each.
    device : str
        Torch device of the solver ('cpu', 'cuda', 'cuda:N').
    dtype : {'float64', 'float32'}
        Precision of the solver's fits (float64: MATLAB's).
    batch_bytes : float or None
        Solve subproblems in padded batches of this size (pays off on a
        GPU only); None solves them one at a time.
    loader_device : str
        Torch device of the trial loader.
    overwrite : bool
        Redo units whose outputs exist and were made with the same
        settings.
    verbose : bool
        Print progress messages.
    load_workers : int
        Trials the streamed run loads at once (threads of this process;
        default 4): 1 loads each trial while the previous one is solved, as
        MATLAB's processAllTrials_Async; more load later trials ahead,
        so that loading no longer sets the pace while the solver keeps up
        (on 32 cores 4 shortened extraction 1.8-2.3x; 8 gained nothing
        more, GIAnT-Python#52). Each
        loaded trial waiting for the solver holds its data (about
        (channels + 1) * pixels * frames * 4 bytes, twice while its
        subproblems are cut out). The prepare stage loads one at a time.
    load_memory_gb : float or None
        With load_workers above 1: load ahead only while the trials
        loaded and not yet handed to the solver are estimated below this
        many GB (from the bytes per line of the extracted trials loaded so
        far; until one has been, and always when none waits, one trial
        loads at a time). None: no limit.
    prepare_workers : int
        Processes that prepare trials at once, each loading one trial at
        a time with a few threads (:func:`~giant_python.pipeline.silo.
        prepare_threads`). 0 (the default): the prepare stage loads its
        trials one after another in the calling process. Each process
        holds one trial while it loads it (several GB; the peak grows
        with the selected pixels).
    trial_workers : int
        Processes that solve trials at once, each solving one trial's
        subproblems one after another with solver_threads threads. 0
        (the default): one trial at a time, its subproblems spread over
        solver_workers processes. Each process holds one trial's
        container.

    giant silo runs the stages on this machine instead of streaming
    when prepare_workers or trial_workers is above 0 (the one left
    at 0 takes the other's value): trials are prepared ahead in
    prepare_workers processes and solved in trial_workers
    processes as their containers arrive
    (:func:`~giant_python.pipeline.silo.stream_local`).

    The loader options and those after them come last, so that positional
    arguments keep their earlier meaning.
    """

    workers: int = 6
    solver_workers: int = 3
    solver_threads: int = 4
    device: str = "cpu"
    dtype: str = "float64"
    batch_bytes: float | None = None
    loader_device: str = "cpu"
    overwrite: bool = False
    verbose: bool = False
    load_workers: int = 4
    load_memory_gb: float | None = None
    prepare_workers: int = 0
    trial_workers: int = 0

    def __post_init__(self) -> None:
        """Validate the options.

        Raises
        ------
        ValueError
            If an option is invalid.
        """
        for name in (
            "workers",
            "solver_workers",
            "solver_threads",
            "load_workers",
        ):
            _positive(name, getattr(self, name), integer=True)
        for name in ("prepare_workers", "trial_workers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.load_memory_gb is not None:
            _positive("load_memory_gb", self.load_memory_gb)
        for name in ("device", "loader_device"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _DEVICE.fullmatch(value):
                raise ValueError(f"{name} must be 'cpu', 'cuda' or 'cuda:N', not {value!r}")
        _choice("dtype", self.dtype, ("float64", "float32"))
        if self.batch_bytes is not None:
            _positive("batch_bytes", self.batch_bytes)
        for name in ("overwrite", "verbose"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")

    def solver_options(self) -> SolverOptions:
        """Return the solver's options.

        Returns
        -------
        SolverOptions
            The options (:class:`~giant_python.extraction.raster.solver.SolverOptions`).
        """
        from ..extraction.raster.solver import SolverOptions

        return SolverOptions(device=self.device, dtype=self.dtype, batch_bytes=self.batch_bytes)

    @property
    def local_stages(self) -> bool:
        """Whether giant silo prepares and solves whole trials in processes of this machine.

        That is instead of streaming (prepare_workers or trial_workers above 0).
        """
        return self.prepare_workers > 0 or self.trial_workers > 0

    @property
    def local_workers(self) -> tuple:
        """The (prepare processes, solver processes) of the local staged run.

        An option left at 0 takes the other's value.
        """
        return (
            self.prepare_workers or self.trial_workers,
            self.trial_workers or self.prepare_workers,
        )


SiloParamsInput = Optional[SiloParams | dict]
SiloExecutionInput = Optional[SiloExecution | dict]


def resolve_silo_options(
    params: SiloParamsInput = None,
    execution: SiloExecutionInput = None,
) -> tuple[SiloParams, SiloExecution]:
    """Resolve SILo's science and execution options.

    Parameters
    ----------
    params : SiloParams, dict or None
        Scientific settings; unknown fields raise TypeError.
    execution : SiloExecution, dict or None
        Run options; unknown fields raise TypeError.

    Returns
    -------
    tuple of SiloParams, SiloExecution
        Fresh validated objects.
    """
    return (
        SiloParams(**_option_values(params, SiloParams)),
        SiloExecution(**_option_values(execution, SiloExecution)),
    )

"""Solved subproblems of one trial-path, in a file: the solve stage's output.

A results file holds the solver's outputs for some or all subproblems of
one container (one trial-path), in the solver's normalized units, and the
trial's record that the collect stage needs besides them (frame lines,
discards, global and user-ROI traces). With it, collecting needs neither the
containers nor the raw data. Several files may cover one container (a
shard per range of its subproblems); :func:`trial_outcome` assembles a
trial from all of them and checks that each subproblem is there once.

File layout (HDF5, row-major, zero-based indices)::

    /                       attributes: format, format_version,
                            code_version, settings_hash (of the solve
                            stage and the subproblem range),
                            solve_settings (the same without the range:
                            equal in every file of one run), container,
                            container_hash, path,
                            trial (both one-based), n_subproblems (of the
                            container), n_pixels, n_sources, photon_scale,
                            extracted (0 for a trial too short to extract),
                            lam_level (the SD the sources' event penalty
                            used: 'law', 'measured' or 'none') and
                            noise_slope (the trial's slope of the network's
                            noise law, NaN without one), in files written
                            since they existed
    /trial/frame_lines      (frames,) one-based lines
    /trial/discard          (frames,) uint8
    /trial/global_f         (channels, frames), file channel order
    /trial/roi_f, roi_fsvd  (rois, channels, frames), analysis order
    /subproblems/index      (k,) the container's subproblems in this file
    /subproblems/<k>/pixels, sources
    /subproblems/<k>/footprints   (pixels, sources)
    /subproblems/<k>/events, ls, f0   (channels, sources, frames)
    /subproblems/<k>/snr    (sources,)
    /subproblems/<k>/f0_image   (channels, pixels) the final baseline
                            averaged over the trial's kept frames, when
                            the run makes F0 images (f0_im_trim_s)
    /subproblems/<k>/f0_core    (channels, sources, frames) each source's
                            core baseline in footprint units
                            (SubproblemResult.f0_core); absent in
                            files written before it existed
    /subproblems/<k>        attribute info (JSON: each fit's iterations,
                            loss, convergence and seconds)
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt

from ... import __version__
from .container import Container
from .solver import (
    SubproblemResult,
    TrialActivity,
    assemble_results,
    check_discard,
    check_f0_image,
    check_result,
    process_result,
)
from .solver_setup import SolverParams, Subproblem
from .trial_data import TrialData

FORMAT = "giant-silo-results"
FORMAT_VERSION = 1


@dataclass
class TrialRecord:
    """What collecting needs of a loaded trial besides its sources.

    Attributes
    ----------
    frame_lines : ndarray of int, shape (frames,)
    discard : ndarray of bool, shape (frames,)
    global_f : ndarray of shape (channels, frames)
        File channel order (MATLAB's CD.global.F).
    roi_f, roi_fsvd : ndarray of shape (rois, channels, frames)
        Analysis channel order (CD.ROIs.F, Fsvd).
    """

    frame_lines: np.ndarray
    discard: np.ndarray
    global_f: np.ndarray
    roi_f: np.ndarray
    roi_fsvd: np.ndarray

    @property
    def n_frames(self) -> int:
        """Frames of the trial."""
        return int(np.asarray(self.frame_lines).size)

    @classmethod
    def from_trial(cls, trial: TrialData | Container) -> TrialRecord:
        """Build the record from a loaded trial or a container.

        The trial is a TrialData or a Container.

        Returns
        -------
        TrialRecord
            The trial's frame lines, discards, and global and user-ROI
            traces.
        """
        return cls(
            frame_lines=np.asarray(trial.frame_lines),
            discard=np.asarray(trial.discard, dtype=bool),
            global_f=np.asarray(trial.global_f),
            roi_f=np.asarray(trial.roi_f),
            roi_fsvd=np.asarray(trial.roi_fsvd),
        )


@dataclass
class TrialOutcome:
    """One trial-path's extraction (MATLAB's E{t}).

    Attributes
    ----------
    record : TrialRecord
    activity : TrialActivity or None
        The sources' footprints and traces (movie units, discards blanked);
        None when the trial was loaded but not extracted (too short).
    """

    record: TrialRecord
    activity: TrialActivity | None = None


@dataclass
class ResultsFile:
    """The content of one results file.

    Attributes
    ----------
    record : TrialRecord
    results : dict
        Subproblem index (in its container) to (pixels, sources,
        SubproblemResult), or to None when read without data.
    attrs : dict
        The file's attributes.
    """

    record: TrialRecord
    results: dict
    attrs: dict


def _json_default(value: object) -> object:
    """Convert NumPy values in a solver's info to JSON types.

    The baseline modes' per-pixel gains are arrays.

    Returns
    -------
    object
        A list for an array, a Python scalar for a NumPy scalar.

    Raises
    ------
    TypeError
        If the value is neither.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def write_results(
    path: str | Path,
    record: TrialRecord,
    results: dict,
    attrs: dict,
) -> Path:
    """Write a results file (see the module docstring).

    The file is written under a temporary name and moved into place when
    complete.

    Parameters
    ----------
    path : str or Path
        Destination (replaced).
    record : TrialRecord
        The trial's record.
    results : dict
        Subproblem index to (pixels, sources, SubproblemResult).
    attrs : dict
        Attributes (container, path, trial, n_subproblems,
        n_pixels, n_sources, photon_scale, extracted,
        settings_hash, ...); format, format_version and
        code_version are added.

    Returns
    -------
    Path
    """
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs["format"] = FORMAT
            f.attrs["format_version"] = FORMAT_VERSION
            f.attrs["code_version"] = __version__
            for key, value in attrs.items():
                f.attrs[key] = value
            t = f.create_group("trial")
            t["frame_lines"] = np.asarray(record.frame_lines, np.int64)
            t["discard"] = np.asarray(record.discard, np.uint8)
            t["global_f"] = np.asarray(record.global_f, np.float64)
            t["roi_f"] = np.asarray(record.roi_f, np.float64)
            t["roi_fsvd"] = np.asarray(record.roi_fsvd, np.float64)
            s = f.create_group("subproblems")
            index = np.array(sorted(results), dtype=np.int64)
            s["index"] = index
            for k in index:
                pixels, sources, r = results[int(k)]
                g = s.create_group(str(int(k)))
                g["pixels"] = np.asarray(pixels, np.int64)
                g["sources"] = np.asarray(sources, np.int64)
                g["footprints"] = np.asarray(r.footprints)
                g["events"] = np.asarray(r.events)
                g["ls"] = np.asarray(r.ls)
                g["f0"] = np.asarray(r.f0)
                g["snr"] = np.asarray(r.snr)
                if r.f0_image is not None:
                    g["f0_image"] = np.asarray(r.f0_image, np.float64)
                if r.f0_core is not None:
                    g["f0_core"] = np.asarray(r.f0_core)
                g.attrs["info"] = json.dumps(r.info, sort_keys=True, default=_json_default)
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return path


def _attr(value: object) -> object:
    """Convert an HDF5 attribute to a Python value.

    Returns
    -------
    object
        A str for bytes, a Python scalar for a NumPy scalar; anything else
        unchanged.
    """
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _check_format(path: str | Path, f: h5py.File) -> None:
    """Raise ValueError unless the open file f is a results file.

    It must be of a version this code reads.

    Raises
    ------
    ValueError
        If f is not a SILo results file, or is of a newer version.
    """
    if _attr(f.attrs.get("format")) != FORMAT:
        raise ValueError(f"{path} is not a SILo results file")
    if int(f.attrs["format_version"]) > FORMAT_VERSION:
        raise ValueError(
            f"{path} has results format {int(f.attrs['format_version'])}"
            f"; this code reads up to {FORMAT_VERSION}"
        )


def read_results(path: str | Path, data: bool = True) -> ResultsFile:
    """Read a results file.

    Parameters
    ----------
    path : str or Path
        The file.
    data : bool
        Read the subproblems' results too (otherwise only the record,
        the attributes and the subproblems' indices: results maps each
        index to None).

    Returns
    -------
    ResultsFile

    Raises
    ------
    ValueError
        If the file is not a results file of a version this code reads.
    """  # noqa: DOC502
    with h5py.File(path, "r") as f:
        _check_format(path, f)
        attrs = {k: _attr(v) for k, v in f.attrs.items()}
        t = f["trial"]
        record = TrialRecord(
            frame_lines=t["frame_lines"][()],
            discard=t["discard"][()].astype(bool),
            global_f=t["global_f"][()],
            roi_f=t["roi_f"][()],
            roi_fsvd=t["roi_fsvd"][()],
        )
        results = {}
        for k in f["subproblems/index"][()]:
            if not data:
                results[int(k)] = None
                continue
            g = f[f"subproblems/{int(k)}"]
            results[int(k)] = (
                g["pixels"][()],
                g["sources"][()],
                SubproblemResult(
                    footprints=g["footprints"][()],
                    events=g["events"][()],
                    ls=g["ls"][()],
                    f0=g["f0"][()],
                    snr=g["snr"][()],
                    info=json.loads(g.attrs["info"]),
                    f0_image=(g["f0_image"][()] if "f0_image" in g else None),
                    f0_core=(g["f0_core"][()] if "f0_core" in g else None),
                ),
            )
        return ResultsFile(record=record, results=results, attrs=attrs)


def trial_outcome(files: Sequence[ResultsFile], params: SolverParams) -> TrialOutcome:
    """Assemble one trial-path from the results files that cover it.

    Each of the container's subproblems must be in exactly one file (or in
    several with equal placement and results), and all files must have
    been solved with the same settings (solve_settings). Footprints
    and traces are assembled (assembleResults) and processed
    (processResult) as MATLAB does after the trial's subproblems are
    solved.

    Parameters
    ----------
    files : sequence of ResultsFile
        All files of one container, read with their data.
    params : SolverParams
        The solver's parameters (kernels of the denoised traces).

    Returns
    -------
    TrialOutcome

    Raises
    ------
    ValueError
        If the files belong to different containers, or a subproblem is
        missing or has different results in two files.
    """
    if not files:
        raise ValueError("no results files for the trial")
    first = files[0].attrs
    record = files[0].record
    merged = _merge(files)
    if not int(first.get("extracted", 1)):
        return TrialOutcome(record=record)
    n_sub = int(first["n_subproblems"])
    if n_sub == 0:
        return TrialOutcome(record=record)
    subs, results = [], []
    for k in range(n_sub):
        pixels, sources, r = merged[k]
        subs.append(_Placement(pixels, sources))
        results.append(r)
    trial = assemble_results(
        subs,
        results,
        int(first["n_pixels"]),
        int(first["n_sources"]),
        float(first["photon_scale"]),
    )
    return TrialOutcome(
        record=record,
        activity=process_result(trial, params, record.discard),
    )


def _merge(files: Sequence[ResultsFile]) -> dict:
    """Check and merge the subproblems of one container's results files.

    Returns
    -------
    dict
        Subproblem index to (pixels, sources, result).

    Raises
    ------
    ValueError
        If a subproblem has two different results, or from
        :func:`_check_one_container` and :func:`_check_complete`.
    """
    _check_one_container([f.attrs for f in files])
    merged: dict = {}
    for f in files:
        for k, item in f.results.items():
            if k in merged and not _same(merged[k], item):
                raise ValueError(f"subproblem {k} has two different results")
            merged[k] = item
    _check_complete(files[0].attrs, merged)
    return merged


def _check_one_container(attrs: Sequence[dict]) -> None:
    """Raise ValueError unless results files are of one container.

    The files (their attributes attrs) must also have been solved with
    the same settings.

    Raises
    ------
    ValueError
        If the files are of different containers or were solved with
        different settings.
    """
    first = attrs[0]
    for a in attrs[1:]:
        for key in ("container", "container_hash", "n_subproblems"):
            if a.get(key) != first.get(key):
                raise ValueError(
                    f"results of different containers ({key}): {first.get(key)} and {a.get(key)}"
                )
        if _solve_settings(a) != _solve_settings(first):
            raise ValueError(
                f"results of {first.get('container')} were solved with different settings"
            )


def _check_complete(first: dict, present: Iterable[int]) -> None:
    """Raise ValueError if a subproblem of an extracted container is missing.

    The container's first file's attributes are first; a subproblem is
    missing if it is not among present.

    Raises
    ------
    ValueError
        If a subproblem of an extracted container is not among present.
    """
    n_sub = int(first["n_subproblems"])
    missing = sorted(set(range(n_sub)) - set(present))
    if missing and int(first.get("extracted", 1)):
        raise ValueError(
            f"{len(missing)} of {n_sub} subproblems of "
            f"{first.get('container')} have no results (first: {missing[0]})"
        )


@dataclass
class TrialShape:
    """A trial's sizes, as the summaries need them before they write any trial.

    See :func:`trial_shape` and :meth:`of`.

    Attributes
    ----------
    n_frames : int
        Frames of the trial's record.
    n_global : int
        Rows of its global traces (global_f).
    trace_shape : tuple or None
        (channels, frames) of its sources' traces; None when the trial
        has no activity (not extracted, or no subproblems), as
        :func:`trial_outcome`'s activity.
    has_core : bool
        Whether its activity has core baselines (f0_core; results
        written before they existed have none).
    """

    n_frames: int
    n_global: int
    trace_shape: tuple | None = None
    has_core: bool = False

    @classmethod
    def of(cls, outcome: TrialOutcome) -> TrialShape:
        """Return the sizes of an assembled trial.

        Returns
        -------
        TrialShape
            The frames, global rows, trace shape and core baselines of the
            outcome.
        """
        act = outcome.activity
        return cls(
            n_frames=outcome.record.n_frames,
            n_global=int(np.shape(outcome.record.global_f)[0]),
            trace_shape=(None if act is None else (int(act.ls.shape[0]), int(act.ls.shape[-1]))),
            has_core=act is not None and act.f0_core is not None,
        )


_RECORD = ("frame_lines", "discard", "global_f", "roi_f", "roi_fsvd")
"""The record's datasets (/trial) that :func:`read_results` reads."""
_RESULT = ("footprints", "events", "ls", "f0", "snr")
"""A subproblem's datasets that :func:`read_results` reads, besides its
placement and its optional f0_image and f0_core."""


@dataclass
class _Layout:
    """A trial's results files as far as :func:`trial_shape` and :func:`trial_ls` need them.

    The files are checked (:func:`_layout`).

    Attributes
    ----------
    attrs : dict
        The first file's attributes.
    record : dict
        The shapes of the first file's record datasets (_RECORD).
    files : list
        (file, indices): each file, open (the handle that was
        checked), and the subproblems 0 .. n_subproblems - 1 it holds
        (each in one file).
    sources : dict
        Subproblem index to its sources.
    channels_frames : tuple or None
        (channels, frames) of the trial's traces; None when the trial
        has no activity.
    has_core : bool
        Whether every subproblem has core baselines (f0_core).
    """

    attrs: dict
    record: dict
    files: list
    sources: dict
    channels_frames: tuple | None = None
    has_core: bool = False


def _scan_file(f: h5py.File) -> tuple | None:
    """Scan an open results file.

    The result is (attrs, record shapes, {index: (pixels, sources,
    shapes)}) of the file: what :func:`read_results` reads, but of the
    datasets other than the placement only the shapes.

    Returns
    -------
    tuple or None
        The scan; None when a dataset or attribute that
        :func:`read_results` reads is missing or its info is not JSON.
    """
    try:
        attrs = {k: _attr(v) for k, v in f.attrs.items()}
        t = f["trial"]
        record = {n: t[n].shape for n in _RECORD}
        subs = {}
        for k in f["subproblems/index"][()]:
            g = f[f"subproblems/{int(k)}"]
            shapes = {n: g[n].shape for n in _RESULT}
            for opt in ("f0_image", "f0_core"):
                shapes[opt] = g[opt].shape if opt in g else None
            json.loads(g.attrs["info"])
            subs[int(k)] = (g["pixels"][()], g["sources"][()], shapes)
    except (KeyError, TypeError, ValueError):
        return None
    return attrs, record, subs


def _integers(index: npt.ArrayLike) -> bool:
    """Whether placement indices are integers (as written).

    Returns
    -------
    bool
        True if the indices have an integer dtype.
    """
    return np.issubdtype(np.asarray(index).dtype, np.integer)


def _layout(paths: Sequence, stack: ExitStack) -> _Layout | None:
    """Check a trial's results files as :func:`trial_outcome` checks them.

    The checks are in the same order and with the same errors, without
    reading their traces: format and version, one container and one
    setting, every subproblem present, each subproblem's placement and the
    shapes of its datasets, the discard mask's length.

    The files are opened in stack and stay open in the layout, so that
    what is read of them afterwards is of the versions checked (a shard
    the solve stage replaces meanwhile is not mixed in).

    Returns
    -------
    _Layout or None
        None where the files cannot be judged without their data: a
        subproblem in more than one file (:func:`trial_outcome` compares
        the results), a dataset or attribute missing, an info that is
        not JSON, a layout that the solve stage does not write
        (:func:`_check_entries`). The caller then assembles the trial,
        which raises what it raises.

    Raises
    ------
    ValueError
        Where :func:`trial_outcome` raises it (and KeyError for a missing
        attribute, as it).
    """
    if not len(paths):
        raise ValueError("no results files for the trial")
    handles, scanned = [], []
    for path in paths:
        f = stack.enter_context(h5py.File(path, "r"))
        _check_format(path, f)
        handles.append(f)
        scanned.append(_scan_file(f))
        if scanned[-1] is None:
            return None
    attrs = [a for a, _, _ in scanned]
    held = [subs for _, _, subs in scanned]
    _check_one_container(attrs)
    where = _owners(held)
    if where is None:
        return None
    first = attrs[0]
    _check_complete(first, where)
    out = _Layout(attrs=first, record=scanned[0][1], files=[], sources={})
    if not int(first.get("extracted", 1)):
        return out
    n_sub = int(first["n_subproblems"])
    if n_sub <= 0:
        return out if n_sub == 0 else None
    entries = [held[where[k]][k] for k in range(n_sub)]
    out.channels_frames = _check_entries(first, entries, out.record)
    if out.channels_frames is None:
        return None
    out.has_core = all(e[2]["f0_core"] is not None for e in entries)
    for i, f in enumerate(handles):
        out.files.append((f, [k for k in range(n_sub) if where[k] == i]))
    out.sources = {k: entries[k][1] for k in range(n_sub)}
    return out


def _owners(held: list) -> dict | None:
    """Return each subproblem's file, from the files' subproblems held.

    Returns
    -------
    dict or None
        Subproblem index to its file's index in held; None when one is
        in several files (:func:`trial_outcome` compares their results).
    """
    where: dict = {}
    for i, subs in enumerate(held):
        for k in subs:
            if k in where:
                return None
            where[k] = i
    return where


def _check_entries(first: dict, entries: list, record: dict) -> tuple[int, int] | None:
    """Check a trial's subproblems and record and return its (channels, frames).

    The trial's subproblems entries ((pixels, sources, shapes) of
    each, in order) and record (its datasets' shapes) pass the checks of
    :func:`assemble_results` and :func:`process_result`, which raise what
    they raise.

    Returns
    -------
    tuple of int or None
        (channels, frames); None, to leave them to the assembly, for
        layouts that the solve stage does not write and where the assembly
        fails elsewhere than in its checks: no channels, no frames or no
        sources, a negative count of pixels, footprints that are not
        two-dimensional, placement indices that are not integers.
    """
    # in trial_outcome's order: its arguments, then subproblem by
    # subproblem, then the discard mask
    n_pixels, n_sources = int(first["n_pixels"]), int(first["n_sources"])
    float(first["photon_scale"])  # an error here comes before the checks
    n_ch, _, n_t = entries[0][2]["events"]
    if min(n_ch, n_t, n_sources) < 1 or n_pixels < 0:
        return None
    if any(len(shapes["footprints"]) != 2 for _, _, shapes in entries):
        return None
    with_image = all(e[2]["f0_image"] is not None for e in entries)
    with_core = all(e[2]["f0_core"] is not None for e in entries)
    for pixels, sources, shapes in entries:
        if not (_integers(pixels) and _integers(sources)):
            return None
        if not with_core:  # assemble_results checks core baselines only
            shapes = {**shapes, "f0_core": None}  # when every one has them
        check_result(pixels, sources, shapes, n_pixels, n_sources, (n_ch, n_t))
        if with_image:
            check_f0_image(shapes["f0_image"], n_ch, shapes["footprints"][0])
    check_discard(int(np.prod(record["discard"])), n_t)
    return int(n_ch), int(n_t)


def _assembled(paths: Sequence, params: SolverParams | None) -> TrialOutcome:
    """Assemble the trial from its results files (:func:`trial_outcome`).

    The solver parameters are the defaults, which only the denoised traces
    depend on.

    Returns
    -------
    TrialOutcome
        The assembled trial.
    """
    return trial_outcome(
        [read_results(p) for p in paths],
        params if params is not None else SolverParams(),
    )


def trial_shape(paths: Sequence, params: SolverParams | None = None) -> TrialShape:
    """Return a trial's sizes from its results files, without assembling it.

    The result is the :class:`TrialShape` of :func:`trial_outcome`'s
    result, or its error.

    Read are the files' attributes, the subproblems' indices, pixels,
    sources and info, and the other datasets' shapes; no traces, no
    footprints and none of the record's data. The files are checked as
    :func:`trial_outcome` checks them, and raise what it raises, for
    results files as silo-solve writes them. Where the check needs
    the data (a subproblem in several files, whose results must be
    equal), a file lacks a dataset, or the layout is one the solve stage
    does not write (no channels, frames or sources, footprints that are
    not two-dimensional, negative counts), the trial is assembled.
    Damage inside a dataset that is not read is not seen.

    Parameters
    ----------
    paths : sequence of str or Path
        All results files of one container.
    params : SolverParams, optional
        For the assembly when it is needed (default: the defaults; the
        sizes do not depend on them).

    Returns
    -------
    TrialShape

    Raises
    ------
    ValueError
        Where :func:`trial_outcome` raises it.
    """  # noqa: DOC502
    with ExitStack() as stack:
        layout = _layout(paths, stack)
    if layout is None:
        return TrialShape.of(_assembled(paths, params))
    rec = layout.record
    return TrialShape(
        n_frames=int(np.prod(rec["frame_lines"])),
        n_global=int(rec["global_f"][0]),
        trace_shape=layout.channels_frames,
        has_core=layout.channels_frames is not None and layout.has_core,
    )


def trial_ls(
    paths: Sequence, channel: int = 0, params: SolverParams | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a trial's least-squares traces of one channel and its SNR.

    The rest of the trial is not assembled.

    The values are, bit for bit, :func:`trial_outcome`'s
    activity.ls[channel] (placed, in movie units, NaN at the discarded
    frames) and activity.snr. Read are what :func:`trial_shape` reads,
    the first file's discard mask, and of each subproblem its ls of
    channel and its snr, from the same open files that were
    checked (a shard replaced meanwhile is not mixed in). The files are
    checked as :func:`trial_shape` says, with the same errors as
    :func:`trial_outcome` for results files as silo-solve writes them;
    where it assembles the trial, the traces are taken from it.

    Parameters
    ----------
    paths : sequence of str or Path
        All results files of one container.
    channel : int
        The channel (analysis order; 0 is the activity channel).
    params : SolverParams, optional
        For the assembly when it is needed (default: the defaults; these
        traces do not depend on them).

    Returns
    -------
    tuple or None
        (ls, snr): ls of shape (sources, frames), float64, and
        snr of shape (sources,); None when the trial has no activity.

    Raises
    ------
    ValueError
        Where :func:`trial_outcome` raises it.
    """  # noqa: DOC502
    with ExitStack() as stack:
        layout = _layout(paths, stack)
        if layout is not None and layout.channels_frames is not None:
            # from the files as they were checked (still open)
            return _read_ls(layout, channel)
    if layout is None:
        out = _assembled(paths, params)
        if out.activity is None:
            return None
        return out.activity.ls[channel], out.activity.snr
    return None


def _read_ls(layout: _Layout, channel: int) -> tuple:
    """Return :func:`trial_ls` of a checked trial with activity, from its open files.

    Returns
    -------
    tuple
        (ls, snr): ls of shape (sources, frames), placed, in movie
        units, NaN at the discarded frames, and snr of shape (sources,).
    """
    n_ch, n_t = layout.channels_frames
    channel = range(n_ch)[channel]  # numpy's indexing of the channels
    attrs = layout.attrs
    first = layout.files[0][0]
    discard = np.asarray(first["trial/discard"][()], dtype=bool).ravel()
    parts: dict = {}
    for f, ks in layout.files:
        for k in ks:
            g = f[f"subproblems/{k}"]
            parts[k] = (g["ls"][channel], g["snr"][()])
    # as assemble_results and process_result: placed in the subproblems'
    # order, scaled, blanked
    n_src = int(attrs["n_sources"])
    ls = np.full((n_src, n_t), np.nan)
    snr = np.full(n_src, np.nan)
    for k in sorted(parts):
        sources = layout.sources[k]
        ls[sources] = parts[k][0]
        snr[sources] = parts[k][1]
    ls = ls * float(attrs["photon_scale"])
    ls[:, discard] = np.nan
    return ls, snr


@dataclass
class _Placement:
    """Where a subproblem's results go.

    This is what assemble_results reads of a :class:`Subproblem`.
    """

    pixels: np.ndarray
    sources: np.ndarray


def _solve_settings(attrs: dict) -> object:
    """Return the hash of how a results file was solved.

    The hash is without its subproblem range (solve_settings).

    Returns
    -------
    object
        The solve_settings attribute; None if the file does not record
        it.
    """
    return attrs.get("solve_settings")


def _same(a: tuple, b: tuple) -> bool:
    """Whether two entries (pixels, sources, result) of one subproblem are equal.

    The placement and the results (NaN equal) are compared.

    Returns
    -------
    bool
        True if the entries are equal.
    """
    if not (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])):
        return False
    for name in ("f0_image", "f0_core"):
        fa, fb = getattr(a[2], name), getattr(b[2], name)
        if (fa is None) != (fb is None) or (
            fa is not None and not np.array_equal(fa, fb, equal_nan=True)
        ):
            return False
    return all(
        np.array_equal(getattr(a[2], n), getattr(b[2], n), equal_nan=True)
        for n in ("footprints", "events", "ls", "f0", "snr")
    )


def subproblem_results(
    subs: Sequence[Subproblem],
    results: Sequence[SubproblemResult],
    indices: Sequence[int] | None = None,
) -> dict:
    """Solved subproblems in the form :func:`write_results` takes.

    Parameters
    ----------
    subs : sequence of Subproblem
        The subproblems (with pixels and sources).
    results : sequence of SubproblemResult
        Their results.
    indices : sequence of int, optional
        Their indices in the container (default: 0, 1, ...).

    Returns
    -------
    dict
        Index to (pixels, sources, result).

    Raises
    ------
    ValueError
        If there is not one result and one index per subproblem.
    """
    if indices is None:
        indices = range(len(subs))
    if not len(subs) == len(results) == len(indices):
        raise ValueError("one result and one index are needed per subproblem")
    return {int(k): (s.pixels, s.sources, r) for k, s, r in zip(indices, subs, results)}

"""A SILo session: its trial table, folders and stage files.

What every SILo stage needs to find its inputs and outputs: the trial
table's fields (read without its reference stack), the folders (raw data,
motion correction, source extraction, the stages' work folder), which
trial-paths pass file verification (verifyFiles.m), and the name of
every stage file.

Work folder layout (default <savedr>/source_extraction/silo; trial and
path numbers one-based, as in MATLAB's file names)::

    localize/path<d>_trial<tttt>.h5     per-trial localization
    plan/path<d>.h5                     the path's extraction plan
    containers/path<d>_trial<tttt>.h5   a trial-path's container
    containers/path<d>_trial<tttt>.skip.json   a trial-path not extracted
    jobs/job_<jjjj>.json                solver jobs (dispatch)
    results/path<d>_trial<tttt>[_s<a>-<b>].h5   solved subproblems
    collect.json                        what the summaries were made from
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path, PurePath
from typing import Optional

import h5py
import numpy as np
import numpy.typing as npt

from ..parallel import BLAS_IDLE, THREAD_VARS, _mapped_paths, spawn_pool

STAGE_VERSION = 3
"""Changes when a stage's outputs change for the same settings.

2: pool workers are spawned on every platform, so on Linux their BLAS
thread counts are the ones asked for (forked workers used all cores).
3: raw frames give no weight to samples taken behind the DMD curtain.
"""

NO_DATA = "none of the selected pixels has a sample"
"""The trial loader's error for a trial without data (the trial is skipped)."""

_THREAD_VARS = THREAD_VARS


def stage_hash(record: dict) -> str:
    """Return the settings hash of a stage's unit.

    Parameters
    ----------
    record : dict
        The stage's settings; hashed together with :data:`STAGE_VERSION`.

    Returns
    -------
    str
        The settings hash.
    """
    from ..extraction.raster.container import settings_hash

    return settings_hash({"stage_version": STAGE_VERSION, **record})


def file_id(path: Path) -> dict:
    """Return a file's identity for a settings hash.

    The identity is its name, size and modification time (nanoseconds).

    A changed or replaced input gets a new identity; so does a copied one
    (a copy has a new modification time), which only costs a rerun.
    Reading every input for a content hash would cost minutes per trial.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    dict
        name, size and mtime_ns of the file.
    """
    st = Path(path).stat()
    return {
        "name": Path(path).name,
        "size": st.st_size,
        "mtime_ns": st.st_mtime_ns,
    }


def recording_ids(dat: Path) -> list:
    """Return the identities of the files a raw recording is read from.

    The identities (:func:`file_id`) are those of its .dat file (all
    files of a CYCLE-split recording) and the
    .meta files whose names begin its name.

    Parameters
    ----------
    dat : Path
        The recording's .dat file.

    Returns
    -------
    list of dict
        The identity of each file, the .dat files first.

    Raises
    ------
    FileNotFoundError
        If the .dat file is not there (also for a CYCLE-split one).
    """
    import re

    dat = Path(dat)
    if not dat.exists():
        raise FileNotFoundError(f"no raw recording {dat}")
    folder = dat.parent
    files = [dat]
    base = re.sub(r"-?CYCLE-?\d+$", "", dat.stem, flags=re.IGNORECASE)
    if base != dat.stem:
        files = sorted(
            p
            for p in folder.glob(f"{base}*.dat")
            if re.fullmatch(re.escape(base) + r"-?CYCLE-?\d+", p.stem, re.IGNORECASE)
        )
    meta = sorted(p for p in folder.glob("*.meta") if dat.stem.startswith(p.stem))
    return [file_id(p) for p in files + meta]


def now() -> str:
    """Return the time as MATLAB's SILo records it.

    Returns
    -------
    str
        The local time in ISO 8601 format, to milliseconds.
    """
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def attr(path: Path, name: str) -> object:
    """Return an attribute of an HDF5 file, or None if absent or unreadable.

    Parameters
    ----------
    path : Path
        The HDF5 file.
    name : str
        The attribute's name.

    Returns
    -------
    object
        The attribute's value (bytes decoded to str); None if it is absent
        or the file is unreadable.
    """
    try:
        with h5py.File(path, "r") as f:
            v = f.attrs.get(name)
    except OSError:
        return None
    return v.decode() if isinstance(v, bytes) else v


# ---------------------------------------------------------------- pools


_BLAS_SETTERS = tuple(
    f"{prefix}openblas_set_num_threads{suffix}"
    for prefix in ("", "scipy_")
    for suffix in ("", "64_", "_64")
)
"""Names OpenBLAS builds give their thread-count setter (plain, and the
prefixed and 64-bit-integer builds that numpy's and scipy's wheels ship)."""


def _loaded_openblas() -> list:
    """Return the paths of the OpenBLAS libraries loaded into this process.

    On Linux these are read from /proc/self/maps; elsewhere there are
    none.

    Returns
    -------
    list of str
        The library paths.
    """
    return [path for path in _mapped_paths() if "openblas" in path]


def limit_blas_threads(threads: int) -> int:
    """Limit the BLAS thread pools already loaded into this process.

    OMP_NUM_THREADS and its relatives are read when a numerical
    library loads, so setting them afterwards changes nothing: numpy's and
    scipy's OpenBLAS keep one thread per core (up to 64 each). This sets
    the count of the loaded libraries themselves: with threadpoolctl
    when it is installed (every BLAS and OpenMP runtime it knows), else
    through the OpenBLAS libraries' own setter (Linux).

    Returns
    -------
    int
        The number of libraries limited (0: none found; the caller's
        thread variables and torch's own count still apply).
    """
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError:
        pass
    else:
        threadpool_limits(limits=int(threads))
        return len(threadpool_info())
    import ctypes

    done = 0
    for path in _loaded_openblas():
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for name in _BLAS_SETTERS:
            setter = getattr(lib, name, None)
            if setter is not None:
                setter(ctypes.c_int(int(threads)))
                done += 1
                break
    return done


def set_threads(threads: int) -> None:
    """Give this process threads numerical threads.

    These are the thread
    variables (for libraries not loaded yet and for child processes), the
    BLAS libraries already loaded (:func:`limit_blas_threads`) and torch.

    Parameters
    ----------
    threads : int
        The thread count.
    """
    for name in _THREAD_VARS:
        os.environ[name] = str(threads)
    limit_blas_threads(threads)
    import torch

    torch.set_num_threads(threads)


def _worker_init(threads: int) -> None:
    """Set a pool worker's thread counts."""
    for name in _THREAD_VARS:
        os.environ[name] = str(threads)
    import torch

    torch.set_num_threads(threads)


def make_pool(workers: int, threads: int, blas_idle: bool = False) -> cf.ProcessPoolExecutor:
    """Return a process pool whose workers use threads threads each.

    The thread variables are set while the workers start, so that the
    numerical libraries see them when they load. The workers are spawned
    on every platform: a forked worker (Linux's default) inherits the
    parent's numerical libraries already loaded with the parent's thread
    count (OpenBLAS: all cores), which the variables can no longer change.
    With blas_idle OpenBLAS's idle threads sleep at once
    (:data:`~giant_python.parallel.BLAS_IDLE`) rather than spin. All the
    workers start before this returns, and a start that fails ends those
    started (:func:`~giant_python.parallel.spawn_pool`).

    Parameters
    ----------
    workers : int
        Worker processes.
    threads : int
        Threads of each worker.
    blas_idle : bool
        Let OpenBLAS's idle threads sleep at once.

    Returns
    -------
    concurrent.futures.ProcessPoolExecutor
        The started pool.
    """
    env = dict.fromkeys(_THREAD_VARS, str(threads))
    if blas_idle:
        env[BLAS_IDLE[0]] = BLAS_IDLE[1]
    return spawn_pool(workers, env, _worker_init, (threads,))[0]


def run_jobs(
    func: Callable, jobs: list, workers: int, threads: int, blas_idle: bool = False
) -> list:
    """Run tasks in a process pool (or here, for one worker).

    Parameters
    ----------
    func : callable
        Applied to each job (picklable for a pool).
    jobs : list
        The jobs.
    workers : int
        Worker processes; at most one runs the jobs here.
    threads : int
        Threads of each worker.
    blas_idle : bool
        See :func:`make_pool`.

    Returns
    -------
    list
        The results of func, in the order of jobs.
    """
    if not jobs:
        return []
    if workers <= 1 or len(jobs) == 1:
        return [func(j) for j in jobs]
    with make_pool(min(workers, len(jobs)), threads, blas_idle) as pool:
        return list(pool.map(func, jobs))


def pool_failure(affected: str) -> RuntimeError:
    """Explain a broken pool without guessing which worker's task died.

    Parameters
    ----------
    affected : str
        What the broken pool was working on.

    Returns
    -------
    RuntimeError
        The error to raise.
    """
    return RuntimeError(
        f"a worker process ended without a result ({affected}): it was "
        "probably killed for lack of memory; every worker holds one "
        "trial, so run fewer of them"
    )


def _decode(value: object) -> str:
    """Return a string element of an HDF5 dataset.

    Parameters
    ----------
    value : object
        The element (bytes or str).

    Returns
    -------
    str
        The element decoded as text.
    """
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _read(f: h5py.File, name: str, row_major: bool) -> np.ndarray | None:
    """Return a dataset in MATLAB orientation (strings decoded), or None.

    Parameters
    ----------
    f : h5py.File
        The open file.
    name : str
        The dataset's name.
    row_major : bool
        Whether the file stores arrays in row-major order (so no transpose).

    Returns
    -------
    np.ndarray or None
        The dataset; None if it is not in the file.
    """
    if name not in f:
        return None
    ds = f[name]
    value = ds[()]
    if ds.dtype.kind in ("O", "S", "U"):
        value = np.vectorize(_decode, otypes=[object])(np.asarray(value))
    value = np.asarray(value)
    if not row_major and value.ndim >= 2:
        value = value.T
    return value


def _grid(value: npt.ArrayLike, shape: tuple[int, int]) -> np.ndarray:
    """Return a per-path, per-trial grid of the table's shape.

    Parameters
    ----------
    value : array-like
        The table's field.
    shape : tuple of int
        The table's (paths, trials).

    Returns
    -------
    np.ndarray
        value reshaped to shape.

    Raises
    ------
    ValueError
        If value does not have shape[0] * shape[1] entries.
    """
    a = np.asarray(value)
    if a.size == shape[0] * shape[1]:
        return a.reshape(shape)
    raise ValueError(f"a trial-table grid has {a.size} entries, not {shape}")


@dataclass
class SiloSession:
    """One SLAP2 session as SILo's stages see it.

    Attributes
    ----------
    table_path : Path
        The trial table.
    datadr : Path
        Folder of the raw .dat files.
    savedr : Path
        The session's output folder (trial table savedr).
    moco_dir : Path
        Motion-correction folder (<savedr>/motion_correction).
    out_dir : Path
        Where the summaries go (<savedr>/source_extraction).
    work_dir : Path
        The stages' files (see the module docstring).
    annotations : Path or None
        annotations.h5 (<savedr>/annotations/annotations.h5).
    filename, fn_reg_ds, fn_adata : ndarray of object, (paths, trials)
        Raw, registered-movie and alignment file names.
    first_line, last_line : ndarray of float, (paths, trials)
        Each trial's lines in its raw file (slap2_info).
    registration_failed : ndarray of bool, (paths, trials)
    keep : ndarray of bool, (paths, trials)
        Trial-paths that pass file verification.
    num_channels : int
    align_hz : float
        Of the registered movies (first kept trial's alignment file).
    """

    table_path: Path
    datadr: Path
    savedr: Path
    moco_dir: Path
    out_dir: Path
    work_dir: Path
    annotations: Optional[Path]
    filename: np.ndarray
    fn_reg_ds: np.ndarray
    fn_adata: np.ndarray
    first_line: np.ndarray
    last_line: np.ndarray
    registration_failed: np.ndarray
    keep: np.ndarray
    num_channels: int
    align_hz: float

    @property
    def n_paths(self) -> int:
        """Imaging paths (DMDs)."""
        return self.filename.shape[0]

    @property
    def n_trials(self) -> int:
        """Trials of the table."""
        return self.filename.shape[1]

    @classmethod
    def open(
        cls,
        table: str | Path,
        moco_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        out_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
        annotations: str | Path | None = None,
        inputs: str = "all",
    ) -> "SiloSession":
        """Read a trial table and verify the session's files.

        Parameters
        ----------
        table : str or Path
            trial_table.h5, or the folder holding it.
        moco_dir, data_dir, out_dir, work_dir : str or Path, optional
            Overrides of <savedr>/motion_correction, the table's
            datadr, <savedr>/source_extraction and
            <out_dir>/silo.
        annotations : str or Path, optional
            The annotations file (default:
            <savedr>/annotations/annotations.h5 if it exists).
        inputs : {'all', 'collect'}
            Which inputs a trial needs to be kept (see :meth:`verify`).

        Returns
        -------
        SiloSession

        Raises
        ------
        ValueError
            If no trial-path passes file verification, or the table is
            not a SLAP2 table.
        """
        table = Path(table)
        if table.is_dir():
            table = table / "trial_table.h5"
        with h5py.File(table, "r") as f:
            row_major = False
            if "row_major" in f:
                row_major = bool(np.asarray(f["row_major"][()]).ravel()[0])
            filename = np.atleast_2d(_read(f, "filename", row_major))
            shape = filename.shape
            fields = {
                k: _read(f, f"motion_correction/{k}", row_major)
                for k in ("fn_reg_ds", "fn_adata", "registration_failed")
            }
            first = _read(f, "slap2_info/first_line", row_major)
            last = _read(f, "slap2_info/last_line", row_major)
            datadr = _read(f, "datadr", row_major)
            savedr = _read(f, "savedr", row_major)
        if first is None or last is None:
            raise ValueError(f"{table} is not a SLAP2 trial table")
        if fields["fn_reg_ds"] is None or fields["fn_adata"] is None:
            raise ValueError(f"{table} has no registration (giant register)")
        savedr = Path(str(savedr.ravel()[0]) if savedr is not None else table.parent)
        datadr = Path(
            data_dir
            if data_dir is not None
            else (str(datadr.ravel()[0]) if datadr is not None else table.parent)
        )
        moco_dir = Path(moco_dir or savedr / "motion_correction")
        out_dir = Path(out_dir or savedr / "source_extraction")
        work_dir = Path(work_dir or out_dir / "silo")
        if annotations is None:
            default = savedr / "annotations" / "annotations.h5"
            annotations = default if default.exists() else None
        failed = fields["registration_failed"]
        failed = (
            np.zeros(shape, bool)
            if failed is None or np.size(failed) != shape[0] * shape[1]
            else _grid(failed, shape).astype(bool)
        )
        session = cls(
            table_path=table,
            datadr=datadr,
            savedr=savedr,
            moco_dir=moco_dir,
            out_dir=out_dir,
            work_dir=work_dir,
            annotations=Path(annotations) if annotations else None,
            filename=filename,
            fn_reg_ds=_grid(fields["fn_reg_ds"], shape),
            fn_adata=_grid(fields["fn_adata"], shape),
            first_line=_grid(first, shape).astype(np.float64),
            last_line=_grid(last, shape).astype(np.float64),
            registration_failed=failed,
            keep=np.zeros(shape, bool),
            num_channels=0,
            align_hz=0.0,
        )
        session.verify(inputs)
        return session

    def movie(self, d: int, t: int) -> Optional[Path]:
        """Return trial-path (d, t)'s registered movie, if it exists.

        Parameters
        ----------
        d : int
            Path index (zero-based).
        t : int
            Trial index (zero-based).

        Returns
        -------
        Path or None
            The movie (.tif or .h5); None if it does not exist.
        """
        name = str(self.fn_reg_ds[d, t] or "")
        if not name:
            return None
        stem = PurePath(name.replace("\\", "/")).stem
        for ext in (".tif", ".h5"):
            p = self.moco_dir / (stem + ext)
            if p.exists():
                return p
        return None

    def alignment(self, d: int, t: int) -> Path:
        """Return trial-path (d, t)'s alignment file.

        Parameters
        ----------
        d : int
            Path index (zero-based).
        t : int
            Trial index (zero-based).

        Returns
        -------
        Path
            The alignment file.
        """
        name = PurePath(str(self.fn_adata[d, t]).replace("\\", "/")).stem
        return self.moco_dir / (name + ".h5")

    def raw(self, d: int, t: int) -> Path:
        """Return trial-path (d, t)'s raw .dat file.

        Parameters
        ----------
        d : int
            Path index (zero-based).
        t : int
            Trial index (zero-based).

        Returns
        -------
        Path
            The raw file.
        """
        return self.datadr / str(self.filename[d, t])

    def verify(self, inputs: str = "all") -> None:
        """Set :attr:`keep` as verifyFiles.m does.

        The registered movie, the
        alignment file and the raw file exist, and registration did not
        fail; read the channels and frame rate of the first kept trial.

        With inputs='collect' only the alignment files are required
        (and registration must not have failed): the dispatch and collect
        stages need neither the registered movies nor the raw data, and
        take the trials to collect from the stages' files.

        Parameters
        ----------
        inputs : {'all', 'collect'}
            Which inputs a trial needs to be kept.

        Raises
        ------
        ValueError
            If inputs is not valid, or no trial passes file
            verification.
        """
        if inputs not in ("all", "collect"):
            raise ValueError("inputs must be 'all' or 'collect'")
        keep = np.zeros(self.filename.shape, bool)
        for d in range(self.n_paths):
            for t in range(self.n_trials):
                if not str(self.filename[d, t] or ""):
                    continue
                ok = self.alignment(d, t).exists() and not self.registration_failed[d, t]
                if inputs == "all":
                    ok = ok and self.movie(d, t) is not None and self.raw(d, t).exists()
                keep[d, t] = ok
        if not keep.any():
            raise ValueError(
                "no trial passes file verification (registered movie, "
                "alignment file, raw file, registration not failed)"
            )
        self.keep = keep
        d, t = (int(i[0]) for i in np.nonzero(keep))
        with h5py.File(self.alignment(d, t), "r") as f:
            self.num_channels = int(np.asarray(f["numChannels"][()]).ravel()[0])
            self.align_hz = float(np.asarray(f["alignHz"][()]).ravel()[0])

    # stage files
    def localize_file(self, d: int, t: int) -> Path:
        """Return the localization file of trial-path (d, t) (zero-based).

        Parameters
        ----------
        d : int
            Path index.
        t : int
            Trial index.

        Returns
        -------
        Path
            The localization file.
        """
        return self.work_dir / "localize" / f"path{d + 1}_trial{t + 1:04d}.h5"

    def plan_file(self, d: int) -> Path:
        """Return the plan file of path d (zero-based).

        Parameters
        ----------
        d : int
            Path index.

        Returns
        -------
        Path
            The plan file.
        """
        return self.work_dir / "plan" / f"path{d + 1}.h5"

    def container_file(self, d: int, t: int) -> Path:
        """Return the container of trial-path (d, t).

        Parameters
        ----------
        d : int
            Path index (zero-based).
        t : int
            Trial index (zero-based).

        Returns
        -------
        Path
            The container file.
        """
        return self.work_dir / "containers" / f"path{d + 1}_trial{t + 1:04d}.h5"

    def skip_file(self, d: int, t: int) -> Path:
        """Return the marker of a trial-path that is not extracted.

        Parameters
        ----------
        d : int
            Path index (zero-based).
        t : int
            Trial index (zero-based).

        Returns
        -------
        Path
            The marker file.
        """
        return self.container_file(d, t).with_suffix(".skip.json")

    def results_file(self, d: int, t: int, span: tuple[int, int] | None = None) -> Path:
        """Return the results file of trial-path (d, t).

        Or of subproblems span = (a, b), a to b - 1.

        Parameters
        ----------
        d : int
            Path index (zero-based).
        t : int
            Trial index (zero-based).
        span : tuple of int, optional
            The subproblems (a, b); None for the whole trial-path.

        Returns
        -------
        Path
            The results file.
        """
        stem = f"path{d + 1}_trial{t + 1:04d}"
        if span is not None:
            stem += f"_s{span[0]:04d}-{span[1] - 1:04d}"
        return self.work_dir / "results" / f"{stem}.h5"

    @property
    def results_dir(self) -> Path:
        """Folder of the results files."""
        return self.work_dir / "results"

    @property
    def jobs_dir(self) -> Path:
        """Folder of the solver jobs."""
        return self.work_dir / "jobs"

    @property
    def baselines_dir(self) -> Path:
        """Default folder of the network's baselines.

        This is where --f0-ckpt
        writes them when no --baseline-dir is given.
        """
        return self.work_dir / "baselines"


def write_skip(path: Path, reason: str, settings_hash: str, plan_hash: str = "") -> None:
    """Mark a trial-path as not extracted.

    The marker is a ``*.skip.json``: the reason, the
    settings hash of the prepare stage and the plan's hash.

    Parameters
    ----------
    path : Path
        The marker file.
    reason : str
        Why the trial-path is not extracted.
    settings_hash : str
        The prepare stage's settings hash.
    plan_hash : str
        The plan's hash.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.partial")
    record = {
        "reason": reason,
        "settings_hash": settings_hash,
        "plan_hash": plan_hash,
    }
    tmp.write_text(json.dumps(record), encoding="utf-8")
    os.replace(tmp, path)


def skip_hash(path: Path, key: str = "settings_hash") -> Optional[str]:
    """Return a hash recorded in a skip marker.

    Parameters
    ----------
    path : Path
        The marker file.
    key : str
        settings_hash or plan_hash.

    Returns
    -------
    str or None
        The hash; None if there is no marker.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))[key]
    except (OSError, ValueError, KeyError, TypeError):
        return None

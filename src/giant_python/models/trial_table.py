"""Trial table model (trialTable struct / trial_table.h5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Slap2Info:
    """SLAP2-specific trial metadata stored alongside the trial table.

    Corresponds to the slap2_info sub-struct in GIAnT-MATLAB. Holds the
    reference stack(s), per-trial line ranges, and inferred timing.

    Attributes
    ----------
    ref_stack : dict
        Reference stack(s), keyed by DMD path, each with image, channels,
        Zs, and the DMD-pixel-to-sample transform.
    first_line, last_line : ndarray or list
        First/last scanned line index for each trial.
    trial_start_time_inferred, trial_end_time_from_pc : ndarray or list
        Inferred and PC-reported trial timing.
    """

    ref_stack: dict = field(default_factory=dict)
    first_line: np.ndarray | list = field(default_factory=list)
    last_line: np.ndarray | list = field(default_factory=list)
    trial_start_time_inferred: np.ndarray | list = field(default_factory=list)
    trial_end_time_from_pc: np.ndarray | list = field(default_factory=list)


@dataclass
class TrialTable:
    """Trial table: the metadata that threads through the whole pipeline.

    Mirrors the trialTable struct and its trial_table.h5 serialization in
    GIAnT-MATLAB. The motion-correction and source-extraction stages append
    their groups (motion_correction, source_extraction) to this same
    structure, so it is the shared state held by :class:`~giant_python.\
pipeline.pipeline.Pipeline`.

    Attributes
    ----------
    datadr : Path or None
        Directory containing the raw data files.
    savedr : Path or None
        Directory in which results are written.
    filename : ndarray or list
        File names, shaped (n_dmds, n_trials).
    true_trial_ix : ndarray or list
        Trial indices, shaped (n_dmds, n_trials).
    epoch : ndarray or list
        Epoch numbers, shaped (n_dmds, n_trials).
    slap2_info : Slap2Info or None
        SLAP2-only metadata (None for Bergamo).
    motion_correction : dict or None
        Populated by the registration stage (registered filenames, alignment
        data filenames, per-trial failure flags, and registration parameters).
    source_extraction : dict or None
        Populated by the extraction stage (analysis params, raw input files).
    """

    datadr: Path | None = None
    savedr: Path | None = None
    filename: np.ndarray | list = field(default_factory=list)
    true_trial_ix: np.ndarray | list = field(default_factory=list)
    epoch: np.ndarray | list = field(default_factory=list)
    slap2_info: Slap2Info | None = None
    motion_correction: dict | None = None
    source_extraction: dict | None = None
    # Provenance only; never a trial-table HDF5 field.
    source_path: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def from_h5(cls, path: str | Path) -> TrialTable:
        """Load a trial table from a MATLAB-compatible trial_table.h5 file.

        Faithful deserialization: the on-disk group hierarchy (README
        trial_table.h5 schema) is mirrored into the model with no path
        resolution or file probing. slap2_info becomes a
        :class:`Slap2Info`; motion_correction / source_extraction stay
        as nested dicts (present only once those stages have run). Callers that
        need a runtime view (absolute fn_adata paths, kept-trial mask, per-
        DMD alignHz) resolve it separately.

        Parameters
        ----------
        path : str or Path
            Path to the trial_table.h5 file.

        Returns
        -------
        TrialTable
            The deserialized trial table.
        """
        from ..io.trial_table import read_trial_table

        return read_trial_table(path)

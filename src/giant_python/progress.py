"""Shared opt-in verbose logging and progress bars.

The BandSILo port stays quiet by default (headless / batch friendly); the
reference's unconditional prints and tqdm bars were dropped. These
helpers restore that feedback opt-in: when verbose is set
(ExecutionOptions.verbose / giant ... --verbose) messages are printed
and long-running loops show a progress bar. tqdm is imported lazily, so a
non-verbose run neither prints nor imports it.
"""

from __future__ import annotations

from collections.abc import Iterable


def log(message: str, verbose: bool) -> None:
    """Print message when verbose is set; otherwise do nothing.

    Parameters
    ----------
    message : str
        The status message to display.
    verbose : bool
        Whether verbose output is enabled.
    """
    if verbose:
        print(message)


def progress(
    iterable: Iterable,
    *,
    desc: str,
    verbose: bool,
    total: int | None = None,
) -> Iterable:
    """Wrap iterable in a tqdm progress bar when verbose is set.

    Returns the iterable unchanged when verbose is False so callers can
    wrap any loop unconditionally at zero cost (and without importing
    tqdm).

    Parameters
    ----------
    iterable : iterable
        The loop iterable to (optionally) wrap.
    desc : str
        Progress-bar label.
    verbose : bool
        Whether to show the bar.
    total : int, optional
        Item count, for iterables without a len (e.g. a generator).

    Returns
    -------
    iterable
        The tqdm-wrapped iterable, or the original iterable.
    """
    if not verbose:
        return iterable
    from tqdm import tqdm

    return tqdm(iterable, desc=desc, total=total)

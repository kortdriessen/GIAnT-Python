"""Raster layout of registered trials, for the F0 network's simulator.

A registered frame is linear in the raw samples: frame formation gives each
raw pixel the weighted mean of its samples around the frame's line time, and
registration resamples the raw pixels by the frame's rigid shift
(:mod:`giant_python.registration.frames`,
:mod:`giant_python.registration.interpolation`). The simulator of
`slap2-F0-network <https://github.com/AllenNeuralDynamics/slap2-F0-network>`_
draws raw photon samples and forms frames as the recording's were formed, so
that its noise has each pixel's own sampling. It does not read raw
recordings; this module writes what it needs, one small file per trial and
imaging path, <stem>_F0LAYOUT.h5:

* which samples every raw pixel gets (the raster's slots: line within the
  cycle, position on the line, pixel, and the slot that shares photon pulses
  with it) and how the trial's frames were formed
  (frame lines, kernel, the frames' motion, the registration window);
* each slot's mean and share of zeros, per channel;
* the events of the trial: a library of measured bursts (one to four
  consecutive non-zero samples), how often each type of burst occurs at
  different brightness, the variance and covariance of consecutive samples
  by brightness, and histograms of the pulse heights and of how a pulse is
  split between a sample and the next one on its line.

:func:`reference_frames` forms registered frames from such a file and the
samples of its slots. It states what the file means and is checked against
registration's movies; it is written for clarity, not speed.

Registrations that undid the online motion correction
(compensateOnline) are supported from version 4 of the file. There a
sample is not placed at its slot's raster pixel but moved by its line's
online offset minus the frame's own (rows follow y, columns x;
:mod:`giant_python.registration.compensation`), so the file also holds the
offsets of every line of the trial's cycles (lines/x, lines/y_eff)
and each frame's own offset (frames/ref_xy).

Conventions: arrays as h5py reads them, in NumPy's orientation. Slot lines
and frame lines are one-based, as everywhere in GIAnT; cycles, pixel
positions and slot indices are zero-based.
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from ..io.slap2_raster import INVALID_SAMPLE, RasterLayout

if TYPE_CHECKING:
    import torch

log = logging.getLogger(__name__)

LAYOUT_VERSION = 4
"""Version of the file layout. 4: every slot's raster position
(slots/row, slots/col); registrations with online compensation
(lines/x, lines/y_eff, frames/ref_xy, y_lead)."""

READABLE_VERSIONS = (3, 4)
"""Versions :func:`read_layout` reads. A version 3 file (registrations
without online compensation only) gets its slots' positions from its pixel
list."""

HEIGHT_BINS = 1024
"""Bins of the pulse-height histograms: heights 1 .. HEIGHT_BINS raw
units, the last bin holding every larger one."""

SPLIT_BINS = 20
"""Bins of the split-fraction histogram over (0, 1)."""

JOINT_BINS = 64
"""Height bins of the joint histogram of split pulses: bin i holds the
heights i * HEIGHT_BINS / JOINT_BINS + 1 .. (i + 1) * HEIGHT_BINS /
JOINT_BINS (16 raw units each), the last one every larger height."""

DIM_ZERO_SHARE = 0.95
"""A pair of consecutive samples counts as dim when both are zero in at
least this share of its cycles. A pulse of the pair's earlier slot then
coincides with one of the later slot's own in at most about 2.5% of its
cycles, usually far fewer; such a coincidence is counted as one split pulse.
Brighter pairs are never used: a recording without dim pairs gets empty
histograms."""

MIN_PAIR_CYCLES = 100
"""A pair needs this many cycles with both samples valid."""

PAIR_CHUNK = 2048
"""Pairs whose samples are compared at once."""

BURST_MAX = 4
"""Longest burst kept in the library, in samples."""

BURST_EXAMPLES = 8192
"""Most examples kept of each burst length, per channel."""

BURST_LEVEL = 2.0
"""Examples of bursts are kept from chains whose mean sample is below this
(raw units; about one event in 100 samples), where unrelated events rarely
touch (they would be read as one longer burst)."""

STRATA_EDGES = (0.0, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
"""Edges of the brightness strata of the burst counts: a chain's mean sample
in raw units. Brighter chains are not counted."""

BURST_BLOCK = 8
"""Cycles per block. A chain's level is its mean over every second block and
its bursts are counted in the other blocks, then the other way round, so
that a chain is not placed among the dim ones because it happened to have
few events where they are counted."""

MIN_BLOCK_CYCLES = 50
"""A chain needs this many valid cycles in the blocks that give its level."""

CELL_STEPS = (10, 20, 50, 100)
"""Step of the total (raw units) in the cells of bursts of 1, 2, 3 and 4
samples (:func:`burst_cells`)."""

CELL_BINS = (41, 31, 17, 11)
"""Bins of the total for each length; the last holds every larger total."""

CELL_SHARES = 3
"""Bins of the smaller part's share of a burst of two samples."""

_CELL_COUNTS = (CELL_BINS[0], CELL_BINS[1] * CELL_SHARES, *CELL_BINS[2:])

N_CELLS = sum(_CELL_COUNTS)
"""Number of burst cells."""

LEVEL_EDGES = tuple(float(0.5 * 2 ** (i / 2)) for i in range(19))
"""Edges of the brightness levels of the sample moments: a chain's mean
sample, 0.5 to 256 raw units in steps of a factor of the square root of
2."""

LEVEL_LAGS = 8
"""The sample moments reach this many samples along the line."""

LEVEL_CHUNK = 1024
"""Chains whose samples are compared at once."""

MIN_REVISITS = 1000
"""With fewer chains whose pixels are visited again within the cycle, the
sample moments are measured against the next cycle."""

_REGISTERED = "_REGISTERED_DOWNSAMPLED-"


def sharing_slots(layout: RasterLayout) -> tuple:
    """Which consecutive samples share photon pulses.

    A pulse on the boundary between two consecutive samples of a line is
    split between them only where the scan runs on from one pixel to its
    neighbour. Where it jumps to another part of the raster (from one ROI
    to the next), the two samples share nothing: on a GFP recording
    (847983) consecutive samples of neighbouring pixels correlate by
    0.17-0.22, those across a jump by -0.01.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.

    Returns
    -------
    nxt : ndarray of int
        For each slot, the slot that shares pulses with it: the one sampled
        right after it on its line if that is a pixel within one row and
        one column of its own, else -1.
    start, end : ndarray of bool
        Whether nothing precedes, or follows, the slot that could share a
        pulse with it: it starts or ends its line, or the scan jumps there.
        A slot beside a sample that is not a raster slot (a gap in
        slot_pos) is neither: that sample is not seen.
    """
    from ..registration.stats.gain import next_slots

    nxt = next_slots(layout.slot_line, layout.slot_pos)
    row = (layout.slot_pixel - 1) // layout.n_cols
    col = (layout.slot_pixel - 1) % layout.n_cols
    to = np.maximum(nxt, 0)
    near = (np.abs(row[to] - row) <= 1) & (np.abs(col[to] - col) <= 1)
    jump = (nxt >= 0) & ~near
    after_jump = np.zeros(nxt.size, dtype=bool)
    after_jump[nxt[jump]] = True
    last_pos = layout.n_per_channel[layout.slot_line - 1] - 1
    start = (layout.slot_pos == 0) | after_jump
    end = (layout.slot_pos == last_pos) | jump
    return np.where(jump, -1, nxt), start, end


def layout_path(movie_path: str | Path) -> Path:
    """Return the layout file of a registered movie.

    <stem>_REGISTERED_DOWNSAMPLED-80Hz.h5 (or .tif) gives
    <stem>_F0LAYOUT.h5 in the same folder; any other name
    <name>_F0LAYOUT.h5.

    Returns
    -------
    Path
        The layout file, in the movie's folder.
    """
    p = Path(movie_path)
    if _REGISTERED in p.name:
        return p.with_name(p.name.split(_REGISTERED, 1)[0] + "_F0LAYOUT.h5")
    return p.with_name(f"{p.stem}_F0LAYOUT.h5")


def slot_statistics(samples: torch.Tensor) -> dict:
    """Mean and share of zeros of every slot.

    Parameters
    ----------
    samples : torch.Tensor of int16
        (channels, slots, cycles) raw samples, -32768 where invalid.

    Returns
    -------
    dict
        mean and zero_share (channels, slots) float32 over each
        slot's valid samples (NaN without any) and valid_share
        (channels, slots) float32.
    """
    import torch

    n_ch, n_slots, n_cycles = samples.shape
    out = {
        k: np.full((n_ch, n_slots), np.nan, np.float32)
        for k in ("mean", "zero_share", "valid_share")
    }
    step = max(1, 4_000_000 // max(1, n_cycles))
    for ch in range(n_ch):
        for a in range(0, n_slots, step):
            x = samples[ch, a : a + step]
            ok = x != INVALID_SAMPLE
            n = ok.sum(1).to(torch.float64)
            total = torch.where(ok, x, 0).to(torch.int64).sum(1)
            zeros = (ok & (x == 0)).sum(1).to(torch.float64)
            some = (n > 0).cpu().numpy()
            n_np = n.cpu().numpy()
            sl = slice(a, a + x.shape[0])
            out["valid_share"][ch, sl] = n_np / max(1, n_cycles)
            mean = np.full(x.shape[0], np.nan)
            zero = np.full(x.shape[0], np.nan)
            mean[some] = total.cpu().numpy()[some] / n_np[some]
            zero[some] = zeros.cpu().numpy()[some] / n_np[some]
            out["mean"][ch, sl] = mean
            out["zero_share"][ch, sl] = zero
    return out


def pulse_statistics(
    samples: torch.Tensor, nxt: np.ndarray, line_end: np.ndarray | None = None
) -> dict:
    """Single-photon pulses measured on dim pairs of consecutive samples.

    A photon's pulse falls into one sample, or is split between a sample
    and the next one on its line. For a pair of consecutive slots (a,
    b) that is dim (:data:`DIM_ZERO_SHARE`), a cycle in which a is
    non-zero, while the samples before a and after b on the line
    are zero, holds one whole event that arrived in a: its height is
    x_a + x_b, and it is split when b is non-zero too, by the
    fraction x_a / (x_a + x_b). Only the events of the earlier slot are
    counted: one of the later slot that is split leaves the pair. The
    share of split events among the counted ones is therefore the
    probability that an event reaches into the next sample, whatever the
    two slots' rates.

    Split events are of two kinds, which the joint histogram of height and
    fraction keeps apart: one pulse on the boundary between the two
    samples (any fraction, the height of an unsplit pulse), and two pulses,
    one in each sample (about twice the height, a fraction near one half).
    On two recordings three in ten split events are of the second kind, far
    more than chance coincidences; they carry most of the covariance of
    consecutive samples.

    The sample before a must be a slot: where a run of samples starts
    (the line's first sample, or after a jump of the scan) the sample
    before it is not recorded but still passes parts of its pulses on, and
    they would be counted as small pulses of a. The sample after b
    must be a slot or not exist (b ends its run): a line can hold
    samples that are not raster slots, and a pulse split with one would be
    counted truncated.

    Parameters
    ----------
    samples : torch.Tensor of int16
        (channels, slots, cycles) raw samples of all slots of the lines
        concerned, -32768 where invalid.
    nxt : ndarray of int
        Each slot's next slot on its line, -1 for none
        (:func:`sharing_slots`, or
        :func:`giant_python.registration.stats.gain.next_slots` for lines of
        neighbouring raster pixels only).
    line_end : ndarray of bool, optional
        Whether nothing follows each slot that could share a pulse with it
        (:func:`sharing_slots`). Default: a slot without a next ends its
        run.

    Returns
    -------
    dict
        Per channel: height_single and height_split (channels,
        HEIGHT_BINS) int64 histograms of the heights of the unsplit and
        the split events of the pairs' earlier slots, split_fraction
        (channels, SPLIT_BINS) int64, split_joint (channels,
        JOINT_BINS, SPLIT_BINS) int64 (split events by height and
        fraction; its sums over either axis are the two histograms before),
        pairs (dim pairs used) and pair_cycles (their cycles in
        which the pair was isolated), each (channels,). Without dim
        pairs the histograms are empty: the recording's pulses cannot be
        measured this way, and brighter pairs, in which unrelated pulses
        often coincide, are not used instead. Among the counted events, the
        share that are two unrelated pulses is about the pulse rate per
        pair cycle, (sum(height_single) + sum(height_split)) /
        pair_cycles.
    """
    import torch

    n_ch, n_slots, _n_cycles = samples.shape
    nxt = np.asarray(nxt, dtype=np.int64)
    first = np.flatnonzero(nxt >= 0)
    second = nxt[first]
    prev = np.full(n_slots, -1, dtype=np.int64)
    prev[second] = first
    before, after = prev[first], nxt[second]
    # the sample before the pair must be seen; the one after it must be
    # seen or not exist
    seen = before >= 0
    if line_end is not None:
        seen &= (after >= 0) | np.asarray(line_end, dtype=bool)[second]
    first, second = first[seen], second[seen]
    before, after = before[seen], after[seen]
    out = {
        "height_single": np.zeros((n_ch, HEIGHT_BINS), np.int64),
        "height_split": np.zeros((n_ch, HEIGHT_BINS), np.int64),
        "split_fraction": np.zeros((n_ch, SPLIT_BINS), np.int64),
        "split_joint": np.zeros((n_ch, JOINT_BINS, SPLIT_BINS), np.int64),
        "pairs": np.zeros(n_ch, np.int64),
        "pair_cycles": np.zeros(n_ch, np.int64),
    }
    if first.size == 0:
        return out
    dev = samples.device

    def rows(ch: int, idx: np.ndarray) -> torch.Tensor:
        """Return the samples of slots idx.

        Zeros and valid where idx is -1: no neighbour on the line.

        Returns
        -------
        torch.Tensor
            The samples of those slots in channel ch, (len(idx), cycles).
        """
        x = samples[ch, torch.from_numpy(np.maximum(idx, 0)).to(dev)]
        none = torch.from_numpy(idx < 0).to(dev)[:, None]
        return torch.where(none, torch.zeros_like(x), x)

    for ch in range(n_ch):
        both_zero = np.zeros(first.size)
        n_valid = np.zeros(first.size)
        for a in range(0, first.size, PAIR_CHUNK):
            sl = slice(a, a + PAIR_CHUNK)
            xa, xb = rows(ch, first[sl]), rows(ch, second[sl])
            ok = (xa != INVALID_SAMPLE) & (xb != INVALID_SAMPLE)
            n = ok.sum(1).to(torch.float64)
            z = (ok & (xa == 0) & (xb == 0)).sum(1).to(torch.float64)
            n_valid[sl] = n.cpu().numpy()
            both_zero[sl] = (z / n.clamp(min=1)).cpu().numpy()
        dim = np.flatnonzero((n_valid >= MIN_PAIR_CYCLES) & (both_zero >= DIM_ZERO_SHARE))
        out["pairs"][ch] = dim.size
        cycles = 0
        for a in range(0, dim.size, PAIR_CHUNK):
            sel = dim[a : a + PAIR_CHUNK]
            xa, xb = rows(ch, first[sel]), rows(ch, second[sel])
            xp, xq = rows(ch, before[sel]), rows(ch, after[sel])
            alone = (xa != INVALID_SAMPLE) & (xb != INVALID_SAMPLE) & (xp == 0) & (xq == 0)
            xa = torch.where(alone, xa, 0).to(torch.int64)
            xb = torch.where(alone, xb, 0).to(torch.int64)
            height = xa + xb
            cycles += int(alone.sum())
            split = (xa > 0) & (xb > 0)
            single = (xa > 0) & (xb == 0)
            for key, mask in (
                ("height_single", single),
                ("height_split", split),
            ):
                h = height[mask].clamp(1, HEIGHT_BINS) - 1
                out[key][ch] += torch.bincount(h, minlength=HEIGHT_BINS).cpu().numpy()
            frac = xa[split].to(torch.float64) / height[split]
            bins = (frac * SPLIT_BINS).to(torch.int64).clamp(0, SPLIT_BINS - 1)
            out["split_fraction"][ch] += torch.bincount(bins, minlength=SPLIT_BINS).cpu().numpy()
            tall = (height[split].clamp(1, HEIGHT_BINS) - 1) * JOINT_BINS
            tall = tall // HEIGHT_BINS
            both = torch.bincount(tall * SPLIT_BINS + bins, minlength=JOINT_BINS * SPLIT_BINS)
            out["split_joint"][ch] += both.reshape(JOINT_BINS, SPLIT_BINS).cpu().numpy()
        out["pair_cycles"][ch] = cycles
    return out


def burst_cells(parts: np.ndarray) -> np.ndarray:
    """Return the type of each burst, for counting how often each type occurs.

    A burst of one sample is typed by its total in steps of 10 raw units
    (41 bins, the last holding every larger total); a burst of two by its
    total in steps of 20 (31 bins) and by the smaller part's share of it
    (three equal bins over 0 to 0.5); a burst of three by its total in
    steps of 50 (17 bins); a burst of four in steps of 100 (11 bins). The
    cells are numbered in that order: 0-40, 41-133 (total bin x 3 + share
    bin), 134-150 and 151-161.

    Parameters
    ----------
    parts : ndarray
        (bursts, length) samples of bursts of one length (1-4).

    Returns
    -------
    ndarray of int64
        (bursts,) cell of each burst.
    """
    parts = np.asarray(parts, dtype=np.float64)
    n = parts.shape[1]
    total = parts.sum(1)
    first = int(np.sum(_CELL_COUNTS[: n - 1]))
    bins = (total // CELL_STEPS[n - 1]).astype(np.int64)
    bins = np.clip(bins, 0, CELL_BINS[n - 1] - 1)
    if n != 2:
        return first + bins
    share = parts.min(1) / np.maximum(total, 1e-9)
    part = np.minimum((share * 2 * CELL_SHARES).astype(np.int64), 2)
    return first + bins * CELL_SHARES + part


def _keep_bursts(out: dict, ch: int, found: list) -> None:
    """Store up to BURST_EXAMPLES of the bursts found of each length.

    They are spread evenly over the bursts found, and stored with their cells.
    """
    for n, items in enumerate(found, start=1):
        if not items:
            continue
        parts = np.concatenate([p for p, _ in items])
        cell = np.concatenate([c for _, c in items])
        if parts.shape[0] == 0:
            continue
        keep = min(BURST_EXAMPLES, parts.shape[0])
        pick = np.linspace(0, parts.shape[0] - 1, keep).round().astype(int)
        out[f"burst_{n}"][ch, :keep] = parts[pick]
        out[f"burst_cell_{n}"][ch, :keep] = cell[pick]
        out["burst_examples"][ch, n - 1] = keep


def _count_bursts(
    out: dict,
    ch: int,
    xs: list[torch.Tensor],
    ok: torch.Tensor,
    use: torch.Tensor,
    edges: torch.Tensor,
    found: list[list],
    sums: list[np.ndarray],
) -> None:
    """Count the bursts of one chunk of chains in the cycles use.

    The chains' levels come from their other cycles.
    """
    import torch

    n_s = int(edges.numel())
    rest = ok & ~use
    n_rest = rest.sum(1)
    level = (sum(xs) * rest).sum(1).to(torch.float64)
    level = level / (len(xs) * n_rest.clamp(min=1))
    stratum = torch.bucketize(level, edges, right=True)
    stratum[n_rest < MIN_BLOCK_CYCLES] = n_s
    st = stratum.cpu().numpy()
    inside = st < n_s
    lib = inside & (level.cpu().numpy() < BURST_LEVEL)
    good = ok & use
    free = good & (xs[0] == 0)

    def per_stratum(values: torch.Tensor) -> np.ndarray:
        """Sum the chains' values by stratum.

        Returns
        -------
        np.ndarray
            The sum of values over the chains inside each stratum.
        """
        v = values.to(torch.float64).cpu().numpy()
        return np.bincount(st[inside], weights=v[inside], minlength=n_s)

    out["strata_free"][ch] += per_stratum(free.sum(1)).astype(np.int64)
    sums[0] += per_stratum((xs[1] * good).sum(1))
    sums[1] += per_stratum(good.sum(1))
    going = free & (xs[1] > 0)
    going &= torch.from_numpy(inside).to(free.device)[:, None]
    for n in range(1, BURST_MAX + 1):
        ends = going & (xs[n + 1] == 0)
        if ends.any():
            rows, cols = torch.nonzero(ends, as_tuple=True)
            parts = torch.stack([x[rows, cols] for x in xs[1 : n + 1]], 1)
            parts = parts.cpu().numpy()
            rows = rows.cpu().numpy()
            cell = burst_cells(parts)
            np.add.at(out["strata_bursts"][ch], (st[rows], cell), 1)
            keep = lib[rows]
            out["burst_counts"][ch, n - 1] += int(keep.sum())
            found[n - 1].append((parts[keep].astype(np.int16), cell[keep]))
        going = going & (xs[n + 1] > 0)
    longer = going.sum(1)
    out["strata_longer"][ch] += per_stratum(longer).astype(np.int64)
    out["burst_counts"][ch, BURST_MAX] += int(longer.cpu().numpy()[lib].sum())


def burst_statistics(samples: torch.Tensor, nxt: np.ndarray) -> dict:
    """Collect the events of a recording.

    The events are a library of bursts of consecutive non-zero samples, and how
    often each type of burst occurs at different brightness.

    The acquisition records an event of the detector as one to a few
    consecutive non-zero samples: one pulse, alone or on the boundary of two
    samples, and groups of pulses that follow each other (two in three in a
    hundred events span three samples on two recordings, far more than
    unrelated pulses would). What matters to the noise of a frame is how an
    event's parts are divided between consecutive samples, so the library
    keeps whole bursts as they were recorded, by length.

    A burst starts in a slot whose sample is non-zero while the sample
    before it is zero, and runs on along the line until a sample is zero.
    Bursts are taken from chains of six consecutive slots (the one before
    the start and five from it), in cycles where all six are valid. Bursts
    longer than :data:`BURST_MAX` are counted only.

    Not every event is a photon of the tissue: some occur at a rate that
    does not depend on brightness, and they are smaller (on 847983 about
    1 300 per million samples, mostly 60-110 raw units in total, against a
    photon peak at 100-120). They make up a sixth of the events of the
    dimmest chains and a hundredth at 10 raw units per sample, so a library
    of dim chains alone misstates the photon events. The counts by stratum
    let a reader separate the two: per type of burst
    (:func:`burst_cells`), the rate rises linearly with the stratum's mean
    for photon events and is constant for the others.

    A chain's stratum is its mean sample over every second block of
    :data:`BURST_BLOCK` cycles; its bursts are counted in the other blocks,
    and then the other way round. Examples are kept from chains below
    :data:`BURST_LEVEL`.

    Parameters
    ----------
    samples : torch.Tensor of int16
        (channels, slots, cycles) raw samples, -32768 where invalid.
    nxt : ndarray of int
        Each slot's sharing partner (:func:`sharing_slots`), -1 for none.

    Returns
    -------
    dict
        burst_counts (channels, BURST_MAX + 1) int64: bursts of 1
        to BURST_MAX samples and longer ones in the chains below
        BURST_LEVEL; burst_examples (channels, BURST_MAX)
        int64: examples kept of each length; burst_1 ... burst_4:
        (channels, BURST_EXAMPLES, length) int16, the samples of the
        kept bursts in scan order, spread evenly over those found (rows
        beyond burst_examples are 0); burst_cell_1 ...
        burst_cell_4: (channels, BURST_EXAMPLES) int16, their
        cells; strata_edges (strata + 1,); strata_free
        (channels, strata) int64: samples in which a burst could have
        started (the sample before zero, all six valid); strata_mean
        (channels, strata): mean sample of the starting slots in the
        counted cycles; strata_bursts (channels, strata, cells)
        int64: bursts by cell; and strata_longer (channels,
        strata) int64: bursts longer than BURST_MAX.
    """
    import torch

    n_ch, n_slots, n_cycles = samples.shape
    nxt = np.asarray(nxt, dtype=np.int64)
    prev = np.full(n_slots, -1, dtype=np.int64)
    prev[nxt[nxt >= 0]] = np.flatnonzero(nxt >= 0)
    n_s = len(STRATA_EDGES) - 1
    out = {
        "burst_counts": np.zeros((n_ch, BURST_MAX + 1), np.int64),
        "burst_examples": np.zeros((n_ch, BURST_MAX), np.int64),
        "strata_edges": np.asarray(STRATA_EDGES, dtype=np.float64),
        "strata_free": np.zeros((n_ch, n_s), np.int64),
        "strata_mean": np.zeros((n_ch, n_s), np.float64),
        "strata_bursts": np.zeros((n_ch, n_s, N_CELLS), np.int64),
        "strata_longer": np.zeros((n_ch, n_s), np.int64),
    }
    for n in range(1, BURST_MAX + 1):
        out[f"burst_{n}"] = np.zeros((n_ch, BURST_EXAMPLES, n), np.int16)
        out[f"burst_cell_{n}"] = np.zeros((n_ch, BURST_EXAMPLES), np.int16)
    # chains: the slot before the start, the start and the four after it
    chain = [prev, np.arange(n_slots)]
    for _ in range(BURST_MAX):
        last = chain[-1]
        chain.append(np.where(last >= 0, nxt[np.maximum(last, 0)], -1))
    starts = np.flatnonzero(np.all([c >= 0 for c in chain], axis=0))
    dev = samples.device
    edges = torch.tensor(STRATA_EDGES[1:], dtype=torch.float64, device=dev)
    odd = (torch.arange(n_cycles, device=dev) // BURST_BLOCK) % 2 == 1
    for ch in range(n_ch):
        found = [[] for _ in range(BURST_MAX)]
        sums = [np.zeros(n_s), np.zeros(n_s)]
        for a in range(0, starts.size, PAIR_CHUNK):
            sel = starts[a : a + PAIR_CHUNK]
            xs = [samples[ch, torch.from_numpy(c[sel]).to(dev)].to(torch.int32) for c in chain]
            ok = xs[0] != INVALID_SAMPLE
            for x in xs[1:]:
                ok &= x != INVALID_SAMPLE
            for use in (odd, ~odd):
                _count_bursts(out, ch, xs, ok, use, edges, found, sums)
        out["strata_mean"][ch] = sums[0] / np.maximum(sums[1], 1)
        _keep_bursts(out, ch, found)
    return out


def _second_visits(
    nxt: np.ndarray, pixel: np.ndarray, line: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray] | None]:
    """Chains of a slot and the :data:`LEVEL_LAGS` slots after it, and of next visits.

    The second chains are those of the same pixels' next visits within the cycle.

    A pixel's next visit is its first one on a later line. Samples of one
    line can share detector pulses, so a second sample of the pixel on the
    same line is not an independent observation (measured against it, the
    shared part of the noise would be taken for brightness).

    A slot whose pixel is negative is no visit of any pixel: slots of
    another plane that sample the same DMD pixels would otherwise stand
    between a pixel's visits on this plane.

    Returns
    -------
    chain, other : list of ndarray
        chain[k]: the k-th slot after each starting slot; other[k]:
        the slot of that pixel's next visit, the visits forming a chain of
        their own. other is None where fewer than
        :data:`MIN_REVISITS` chains are visited again (a raster that
        samples each pixel once per cycle); chain then holds every
        chain.
    """
    n = nxt.size
    chain = [np.arange(n)]
    for _ in range(LEVEL_LAGS):
        last = chain[-1]
        chain.append(np.where(last >= 0, nxt[np.maximum(last, 0)], -1))
    whole = np.all([c >= 0 for c in chain], axis=0)
    # each slot's first visit of the same pixel on a later line
    pixel = np.asarray(pixel, dtype=np.int64)
    key = pixel * (int(np.max(line, initial=0)) + 1) + line
    order = np.argsort(key, kind="stable")
    later = np.searchsorted(key[order], key, side="right")
    cand = order[np.minimum(later, max(n - 1, 0))] if n else order
    found = (later < n) & (pixel[cand] == pixel) & (pixel >= 0)
    again = np.where(found, cand, -1)
    other = [np.where(c >= 0, again[np.maximum(c, 0)], -1) for c in chain]
    fine = whole & np.all([o >= 0 for o in other], axis=0)
    for k in range(LEVEL_LAGS):
        fine &= nxt[np.maximum(other[k], 0)] == other[k + 1]
    if fine.sum() >= MIN_REVISITS:
        return [c[fine] for c in chain], [o[fine] for o in other]
    return [c[whole] for c in chain], None


def level_statistics(
    samples: torch.Tensor, nxt: np.ndarray, pixel: np.ndarray, line: np.ndarray
) -> dict:
    """Variance of a sample and its covariance with the samples after it on the line.

    Both are taken by local brightness. With events that add up, both are
    proportional to the mean. On two recordings they rise faster at bright
    samples (where more than a tenth of the samples are non-zero): from the
    dimmest to the brightest samples of 847983, by 3% (variance), a quarter
    (covariance with the next sample) and more beyond. This table records it.

    The moments are measured against a second observation of the same
    tissue, so that brightness that changes with brain motion does not
    count: the next visit of the same pixels within the cycle, on a later
    line (some milliseconds later), or, for a raster that samples each
    pixel on one line per cycle, the same slots one cycle later. With x
    and y the two observations of a slot and of the k-th slot after it,
    the covariance is the mean of x0 xk + y0 yk - x0 yk - y0 xk over
    two (the two visits may differ by a constant factor, which is taken
    from their means).
    Chains are grouped by the mean of their samples over the trial.

    Parameters
    ----------
    samples : torch.Tensor of int16
        (channels, slots, cycles) raw samples, -32768 where invalid.
    nxt : ndarray of int
        Each slot's sharing partner (:func:`sharing_slots`), -1 for none.
    pixel, line : ndarray of int
        Each slot's pixel and line within the cycle. A negative pixel marks
        a slot that is not to count as a visit (a slot of another plane).

    Returns
    -------
    dict
        level_edges (levels + 1,); level_samples (channels,
        levels) int64: pairs of observations; level_mean and
        level_zero (channels, levels): mean sample and share of
        zeros; level_moments (channels, levels, LEVEL_LAGS + 1):
        variance of a sample and covariance with the 1st to 8th sample
        after it (raw units squared; 0 without samples); and
        level_revisits (scalar uint8): 1 if the second observation is
        the next visit within the cycle, 0 if the next cycle.
    """
    import torch

    n_ch = samples.shape[0]
    nxt = np.asarray(nxt, dtype=np.int64)
    chain, other = _second_visits(nxt, np.asarray(pixel), np.asarray(line))
    shift = 0 if other is not None else 1
    if other is None:
        other = chain
    n_l = len(LEVEL_EDGES) - 1
    out = {
        "level_edges": np.asarray(LEVEL_EDGES, dtype=np.float64),
        "level_samples": np.zeros((n_ch, n_l), np.int64),
        "level_mean": np.zeros((n_ch, n_l), np.float64),
        "level_zero": np.zeros((n_ch, n_l), np.float64),
        "level_moments": np.zeros((n_ch, n_l, LEVEL_LAGS + 1), np.float64),
        "level_revisits": np.uint8(shift == 0),
    }
    dev = samples.device
    edges = torch.tensor(LEVEL_EDGES, dtype=torch.float64, device=dev)
    for ch in range(n_ch):
        acc = np.zeros((n_l, LEVEL_LAGS + 4))
        for a in range(0, chain[0].size, LEVEL_CHUNK):
            sl = slice(a, a + LEVEL_CHUNK)
            xs = [samples[ch, torch.from_numpy(c[sl]).to(dev)] for c in chain]
            ys = [samples[ch, torch.from_numpy(c[sl]).to(dev)] for c in other]
            if shift:
                xs = [x[:, :-shift] for x in xs]
                ys = [y[:, shift:] for y in ys]
            ok = xs[0] != INVALID_SAMPLE
            for v in xs[1:] + ys:
                ok &= v != INVALID_SAMPLE
            zeros = ((xs[0] == 0) & ok).sum(1) + ((ys[0] == 0) & ok).sum(1)
            xs = [x.to(torch.float64) * ok for x in xs]
            ys = [y.to(torch.float64) * ok for y in ys]
            n = ok.sum(1)
            sx = sum(x.sum(1) for x in xs)
            sy = sum(y.sum(1) for y in ys)
            level = (sx + sy) / (2 * len(xs) * n.clamp(min=1))
            b = torch.bucketize(level, edges, right=True) - 1
            good = (b >= 0) & (b < n_l) & (n >= MIN_PAIR_CYCLES)
            good &= (sx > 0) & (sy > 0)
            ratio = torch.ones_like(sx) if shift else sx / sy.clamp(min=1e-9)
            cols = [n.to(torch.float64), (xs[0] + ys[0]).sum(1) / 2]
            cols.append(zeros.to(torch.float64) / 2)
            for k in range(LEVEL_LAGS + 1):
                within = (xs[0] * xs[k]).sum(1) + (ys[0] * ys[k]).sum(1)
                across = (xs[0] * ys[k]).sum(1) * ratio
                across = across + (ys[0] * xs[k]).sum(1) / ratio.clamp(1e-9)
                cols.append((within - across) / 2)
            vals = torch.stack(cols, 1)[good].cpu().numpy()
            bins = b[good].cpu().numpy()
            for j in range(vals.shape[1]):
                acc[:, j] += np.bincount(bins, weights=vals[:, j], minlength=n_l)
        n = np.maximum(acc[:, 0], 1)
        out["level_samples"][ch] = acc[:, 0].astype(np.int64)
        out["level_mean"][ch] = acc[:, 1] / n
        out["level_zero"][ch] = acc[:, 2] / n
        out["level_moments"][ch] = acc[:, 3:] / n[:, None]
    return out


def trial_layout(
    dat: str | Path,
    first_line: float,
    last_line: float,
    adata: str | Path,
    settings: dict | None = None,
    device: str = "cpu",
) -> dict:
    """Build the layout record of one registered trial and path.

    Parameters
    ----------
    dat : str or Path
        The trial's raw recording.
    first_line, last_line : float
        The trial's line range (trial table).
    adata : str or Path
        The trial's alignment file.
    settings : dict, optional
        The trial table's registration settings, for registrations that do
        not record their own (GIAnT-MATLAB's).
    device : str
        Where the samples are held.

    Returns
    -------
    dict
        attrs and the arrays :func:`write_layout` stores.

    Raises
    ------
    ValueError
        For a registration whose frame times, window or online compensation
        differ from the alignment file's.
    """
    import torch

    from ..pipeline.reg_stats import _source, read_alignment, registration_params

    al = read_alignment(adata)
    comp = bool(al["compensated"])
    params = registration_params(al, settings)
    layout, source, ds = _source(dat, first_line, last_line, al, params, device)
    former, win = source.former, source.window
    h, w = win.shape
    pad_r, pad_c = al["out_shape"][0] - h, al["out_shape"][1] - w
    if pad_r != pad_c or pad_r < 0 or pad_r % 2:
        raise ValueError(
            f"{adata}: registered frame {al['out_shape']} does not fit the "
            f"window {(h, w)} with an equal margin on every side"
        )
    # the raster pixels whose samples the frames use: with compensation
    # every pixel of the plane (the window is the raster's extent, and a
    # sample may land on another pixel), else those inside the window
    inside = np.arange(former.pixels.size) if comp else source.pixels.cpu().numpy()
    ids = former.pixels[inside]  # one-based DMD pixel IDs, ascending
    # window positions (zero-based) of those raster pixels
    in_rows = former.rows[inside] - (int(win.trim_rows[0]) - 1)
    in_cols = former.cols[inside] - (int(win.trim_cols[0]) - 1)
    plane = layout.line_fast_z[layout.slot_line - 1] == former.z_idx
    at = np.minimum(np.searchsorted(ids, layout.slot_pixel), ids.size - 1)
    slots = np.flatnonzero(plane & (ids[at] == layout.slot_pixel))
    nxt_all, _, line_end = sharing_slots(layout)
    renumber = np.full(layout.slot_line.size, -1, dtype=np.int64)
    renumber[slots] = np.arange(slots.size)
    nxt = nxt_all[slots]
    nxt = np.where(nxt >= 0, renumber[np.maximum(nxt, 0)], -1)
    samples = former._samples
    stats = slot_statistics(samples[:, torch.from_numpy(slots).to(samples.device)])
    shared = np.where(plane, nxt_all, -1)
    pulses = pulse_statistics(samples, shared, line_end)
    pulses.update(burst_statistics(samples, shared))
    pulses.update(
        level_statistics(
            samples,
            shared,
            np.where(plane, layout.slot_pixel, -1),
            layout.slot_line,
        )
    )
    p = layout.lines_per_cycle
    dt = int(source.dt)
    attrs = {
        "layout_version": LAYOUT_VERSION,
        "recording": Path(dat).name,
        "alignment": Path(adata).name,
        "lines_per_cycle": int(p),
        "line_period_s": float(layout.line_period_s),
        "total_lines": int(layout.total_lines),
        "dmd_rows": int(layout.n_rows),
        "dmd_cols": int(layout.n_cols),
        "num_channels": int(layout.num_channels),
        "align_hz": float(al["align_hz"]),
        "kernel_dt_lines": dt,
        "reach_lines": int(max(3 * dt, p)),
        "cycle0": int(former.cycle0),
        "n_cycles": int(former.n_cycles),
        "first_line": float(first_line),
        "last_line": float(last_line),
        "window_row0": int(win.trim_rows[0]) - 1,
        "window_col0": int(win.trim_cols[0]) - 1,
        "window_rows": int(h),
        "window_cols": int(w),
        "margin": int(pad_r // 2),
        "unlit_masked": bool(al["unlit_masked"]),
        "compensated": comp,
        "dim_zero_share": DIM_ZERO_SHARE,
        "burst_level": BURST_LEVEL,
    }
    win_rows = win.rows.cpu().numpy().astype(np.int64)
    win_cols = win.cols.cpu().numpy().astype(np.int64)
    slot_rows, slot_cols = in_rows[at[slots]], in_cols[at[slots]]
    extra = {}
    if comp:
        # the pixels that frames report are those a sample can land on;
        # a slot's own raster pixel need not be one of them
        lookup = np.full(h * w, -1, dtype=np.int64)
        lookup[win_rows * w + win_cols] = np.arange(win_rows.size)
        slot_pixel = lookup[slot_rows * w + slot_cols]
        off = source.compensation
        a = int(former.cycle0) * int(p)
        b = a + int(former.n_cycles) * int(p)
        attrs["y_lead"] = np.asarray(off.y_lead, dtype=np.int64)
        extra = {
            "lines/x": off.x[a:b].astype(np.int16),
            "lines/y_eff": off.y_eff[a:b].astype(np.int16),
            "frames/ref_xy": np.asarray(source.references(ds), np.int16),
        }
    else:
        slot_pixel = at[slots]
    return {
        "attrs": attrs,
        "frames/lines": np.asarray(ds, dtype=np.int64),
        "frames/motion": np.asarray(al["motion"], dtype=np.float64),
        **extra,
        "slots/index": slots.astype(np.int64),
        "slots/line": layout.slot_line[slots].astype(np.int32),
        "slots/pos": layout.slot_pos[slots].astype(np.int32),
        "slots/pixel": slot_pixel.astype(np.int32),
        "slots/row": slot_rows.astype(np.int32),
        "slots/col": slot_cols.astype(np.int32),
        "slots/next": nxt.astype(np.int32),
        "slots/line_end": line_end[slots].astype(np.uint8),
        "slots/mean": stats["mean"],
        "slots/zero_share": stats["zero_share"],
        "slots/valid_share": stats["valid_share"],
        "pixels/row": win_rows.astype(np.int32),
        "pixels/col": win_cols.astype(np.int32),
        **{f"photon/{k}": v for k, v in pulses.items()},
    }


def write_layout(path: str | Path, record: dict) -> None:
    """Write a layout record (:func:`trial_layout`) to path.

    The file is written under a temporary name and moved into place.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    try:
        with h5py.File(tmp, "w") as f:
            for key, value in record["attrs"].items():
                f.attrs[key] = value
            for key, value in record.items():
                if key == "attrs":
                    continue
                arr = np.asarray(value)
                f.create_dataset(
                    key,
                    data=arr,
                    compression="gzip" if arr.size > 64 else None,
                    shuffle=arr.size > 64,
                )
        tmp.replace(path)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_layout(path: str | Path) -> dict:
    """Read a layout file.

    Returns
    -------
    dict
        attrs (dict) and the datasets under their paths
        (frames/lines and so on) as NumPy arrays. A version 3 file is
        returned with slots/row and slots/col (its slots' pixels in
        its pixel list).

    Raises
    ------
    ValueError
        If the file's layout version is not one of READABLE_VERSIONS.
    """
    out = {}
    with h5py.File(path, "r") as f:
        version = int(f.attrs.get("layout_version", 0))
        if version not in READABLE_VERSIONS:
            raise ValueError(
                f"{path}: layout version {version}, expected one of {READABLE_VERSIONS}"
            )
        out["attrs"] = {
            k: (v.item() if isinstance(v, np.generic) else v) for k, v in f.attrs.items()
        }

        def visit(name: str, obj: h5py.HLObject) -> None:
            """Collect every dataset."""
            if isinstance(obj, h5py.Dataset):
                out[name] = obj[()]

        f.visititems(visit)
    if "slots/row" not in out:  # version 3: the slots' own pixels are listed
        pix = out["slots/pixel"].astype(np.int64)
        out["slots/row"] = out["pixels/row"][pix]
        out["slots/col"] = out["pixels/col"][pix]
    return out


def _corner_values(image: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """``image`` at rows x cols, NaN outside it.

    Returns
    -------
    np.ndarray
        The values of image at rows x cols, NaN where a row or column lies outside
        the image.
    """
    h, w = image.shape
    out = image[np.clip(rows, 0, h - 1)][:, np.clip(cols, 0, w - 1)].copy()
    out[(rows < 0) | (rows >= h)] = np.nan
    out[:, (cols < 0) | (cols >= w)] = np.nan
    return out


def reference_frames(
    layout: dict, samples: np.ndarray, frames: Sequence[int] | None = None
) -> np.ndarray:
    """Return registered frames of the samples of a layout file's slots.

    The definition of the file's contents: each raw pixel's value at a
    frame is the weighted mean of its valid samples within reach_lines
    of the frame's line, with weights ``exp(-|line distance| /
    kernel_dt_lines)``; the pixel's freshness is the first channel's summed
    weights. A sample belongs to its slot's raster pixel (slots/row,
    slots/col in the window); in a file of a registration with online
    compensation it belongs to that pixel moved by (lines/y_eff -
    ref_y, lines/x - ref_x) rows and columns, the offsets of its line
    less the frame's own (frames/ref_xy), and is left out if that lies
    outside the window. The registered pixel (i, j) (zero-based, on the
    window
    padded by margin) reads the raw window at (i - margin + motion_r,
    j - margin + motion_c): the four pixels around that position, each
    with its bilinear coefficient times its freshness. It is NaN where any
    of the four has no valid sample or lies outside the window, and in
    frames without motion.

    Parameters
    ----------
    layout : dict
        A layout file's contents (:func:`read_layout`).
    samples : ndarray
        (channels, slots, cycles) raw values of the file's slots (in
        its order) for the cycles cycle0 ... cycle0 + n_cycles - 1;
        -32768 marks invalid samples.
    frames : sequence of int, optional
        Zero-based frames to form (default: all).

    Returns
    -------
    ndarray of float64
        (channels, frames, window_rows + 2 margin, window_cols + 2
        margin).
    """
    at = layout["attrs"]
    p, dt, reach = (
        at["lines_per_cycle"],
        at["kernel_dt_lines"],
        at["reach_lines"],
    )
    h, w, m = at["window_rows"], at["window_cols"], at["margin"]
    lines = layout["frames/lines"]
    motion = layout["frames/motion"]
    slot_line = layout["slots/line"].astype(np.int64)
    slot_r = layout["slots/row"].astype(np.int64)
    slot_c = layout["slots/col"].astype(np.int64)
    comp = bool(at.get("compensated", False))
    if comp:
        off_x = layout["lines/x"].astype(np.int64)
        off_y = layout["lines/y_eff"].astype(np.int64)
        ref = layout["frames/ref_xy"].astype(np.int64)
    n_ch, _n_slots, n_cycles = samples.shape
    x = np.asarray(samples, dtype=np.float64)
    valid = np.asarray(samples) != INVALID_SAMPLE
    index = np.arange(lines.size) if frames is None else np.asarray(frames)
    out = np.full((n_ch, index.size, h + 2 * m, w + 2 * m), np.nan)
    cycles = at["cycle0"] + np.arange(n_cycles)
    for k, i in enumerate(index):
        t = int(lines[i])
        if not np.all(np.isfinite(motion[i])):
            continue
        # the cycles with a line in reach, and their samples' weights
        near = np.flatnonzero((cycles * p + p >= t - reach) & (cycles * p + 1 <= t + reach))
        line = cycles[near][None, :] * p + slot_line[:, None]  # one-based
        dist = np.abs(t - line)
        wgt = np.where(dist <= reach, np.exp(-dist / dt), 0.0)
        # where each sample goes: its slot's pixel, moved by its line's
        # online offset less the frame's own (rows follow y, columns x)
        rows = np.broadcast_to(slot_r[:, None], line.shape)
        cols = np.broadcast_to(slot_c[:, None], line.shape)
        if comp:
            at_line = line - 1 - at["cycle0"] * p
            rows = rows + off_y[at_line] - ref[i, 1]
            cols = cols + off_x[at_line] - ref[i, 0]
        landed = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
        dest = np.where(landed, rows * w + cols, 0).ravel()
        num = np.zeros((n_ch, h * w))
        den = np.zeros((n_ch, h * w))
        for ch in range(n_ch):
            ok = valid[ch][:, near] & landed
            wv = np.where(ok, wgt, 0.0)
            np.add.at(num[ch], dest, (wv * x[ch][:, near]).ravel())
            np.add.at(den[ch], dest, wv.ravel())
        with np.errstate(invalid="ignore", divide="ignore"):
            raw = np.where(den > 0, num / den, np.nan).reshape(n_ch, h, w)
        fresh = den[0].reshape(h, w)
        # the output grid's positions in the window (zero-based)
        pos_r = np.arange(h + 2 * m) - m + float(motion[i, 0])
        pos_c = np.arange(w + 2 * m) - m + float(motion[i, 1])
        fr = pos_r[0] - np.floor(pos_r[0])
        fc = pos_c[0] - np.floor(pos_c[0])
        r_lo, r_hi = np.floor(pos_r).astype(int), np.ceil(pos_r).astype(int)
        c_lo, c_hi = np.floor(pos_c).astype(int), np.ceil(pos_c).astype(int)
        corners = (
            (r_lo, c_lo, (1 - fc) * (1 - fr)),
            (r_lo, c_hi, fc * (1 - fr)),
            (r_hi, c_lo, (1 - fc) * fr),
            (r_hi, c_hi, fc * fr),
        )
        den_out = np.zeros((h + 2 * m, w + 2 * m))
        num_out = np.zeros((n_ch, h + 2 * m, w + 2 * m))
        for rows, cols, coef in corners:
            cf = coef * _corner_values(fresh, rows, cols)
            den_out += cf
            for ch in range(n_ch):
                num_out[ch] += cf * _corner_values(raw[ch], rows, cols)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, k] = num_out / den_out
    return out


def export_layouts(
    trial_table: str | Path,
    out_dir: str | Path | None = None,
    *,
    datadr: str | Path | None = None,
    moco: str | Path | None = None,
    device: str = "cpu",
    overwrite: bool = False,
    paths: Sequence[int] | None = None,
    trials: Sequence[int] | None = None,
) -> list:
    """Layout files of every registered trial of a trial table.

    Parameters
    ----------
    trial_table : str or Path
        A trial table with motion_correction (it is not changed).
    out_dir : str or Path, optional
        Folder for the files (default: next to each registered movie).
    datadr, moco : str or Path, optional
        The raw-data folder and the motion-correction folder, if they moved
        since the table was written.
    device : str
        'cpu' (default), 'auto', 'cuda' or 'cuda:N': where
        each trial's samples are held.
    overwrite : bool
        Write files that exist again.
    paths, trials : sequence of int, optional
        One-based paths (DMDs) and trials (default: all).

    Returns
    -------
    list of dict
        Per trial: out, error (None if written or kept) and
        seconds.

    Raises
    ------
    ValueError
        If the trial table has no slap2_info.
    FileNotFoundError
        If a trial's adata file is missing; this is caught and recorded in that
        trial's error rather than propagated.
    """
    from ..io.trial_table import read_trial_table
    from ..pipeline.reg_stats import _grid, _selected, _table_settings
    from ..pipeline.register import recorded_cells
    from ..registration.multiroi import resolve_device

    path = Path(trial_table)
    tt = read_trial_table(path)
    if tt.slap2_info is None:
        raise ValueError("the trial table has no slap2_info")
    files = np.atleast_2d(np.asarray(tt.filename, dtype=object))
    shape = files.shape
    mc = tt.motion_correction or {}
    fn_reg = _grid(mc.get("fn_reg_ds", np.full(shape, "")), shape)
    fn_ad = _grid(mc.get("fn_adata", np.full(shape, "")), shape)
    first = np.asarray(tt.slap2_info.first_line, float).reshape(shape)
    last = np.asarray(tt.slap2_info.last_line, float).reshape(shape)
    present = recorded_cells(files) & recorded_cells(fn_reg)
    present &= _selected(shape, paths, trials)
    moco = Path(moco) if moco else Path(tt.savedr) / "motion_correction"
    datadr = Path(datadr) if datadr else Path(tt.datadr)
    settings = _table_settings(path)
    dev = str(resolve_device(device))
    results = []
    for d, t in zip(*np.nonzero(present)):
        movie, adata = moco / str(fn_reg[d, t]), moco / str(fn_ad[d, t])
        out = layout_path(movie)
        if out_dir is not None:
            out = Path(out_dir) / out.name
        res = {"out": str(out), "error": None, "seconds": 0.0}
        results.append(res)
        if out.exists() and not overwrite:
            log.info("%s exists; skipping", out.name)
            continue
        start = time.perf_counter()
        try:
            if not adata.exists():
                raise FileNotFoundError(f"{adata.name} is missing")
            record = trial_layout(
                datadr / str(files[d, t]),
                float(first[d, t]),
                float(last[d, t]),
                adata,
                settings,
                dev,
            )
            record["attrs"]["path"] = int(d) + 1
            record["attrs"]["trial"] = int(t) + 1
            write_layout(out, record)
        except Exception as exc:  # reported per trial
            log.exception("layout failed for %s", movie.name)
            res["error"] = repr(exc)
        res["seconds"] = time.perf_counter() - start
    return results


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Arguments of giant export-f0-layout."""
    parser.add_argument("trial_table", help="Path to trial_table.h5.")
    parser.add_argument(
        "--out",
        default=None,
        help="Folder for the layout files (default: next to each registered movie).",
    )
    parser.add_argument(
        "--datadr",
        default=None,
        help="Raw-data folder, if it moved since the table was written.",
    )
    parser.add_argument(
        "--moco",
        default=None,
        help="Motion-correction folder (default: <savedr>/motion_correction).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="'cpu' (default), 'auto', 'cuda' or 'cuda:N'.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Write layout files that exist again.",
    )
    for name in ("paths", "trials"):
        parser.add_argument(
            f"--{name}",
            type=lambda v: [int(x) for x in v.split(",") if x],
            default=None,
            help=f"One-based {name}, comma-separated (default: all).",
        )


def run_command(args: argparse.Namespace) -> int:
    """Handle giant export-f0-layout; nonzero if a trial failed.

    Returns
    -------
    int
        Process exit code: 1 if any trial failed, else 0.
    """
    if getattr(args, "verbose", False):
        logging.basicConfig(level=logging.INFO)
    results = export_layouts(
        args.trial_table,
        args.out,
        datadr=args.datadr,
        moco=args.moco,
        device=args.device,
        overwrite=args.overwrite,
        paths=args.paths,
        trials=args.trials,
    )
    failed = [r for r in results if r["error"] is not None]
    print(
        f"giant export-f0-layout: {len(results) - len(failed)} of "
        f"{len(results)} trials written or kept."
    )
    for r in failed:
        print(f"  failed: {r['out']}: {r['error']}")
    return 1 if failed else 0

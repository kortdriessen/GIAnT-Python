"""Raster sample layout, raw sample reads and line headers of SLAP2 files.

The vendor reader (slap2_utils) parses the file header and parse plan;
this module turns them into flat tables for reading every raster sample of a
range of cycles at once, as GIAnT-MATLAB's slap2FrameSums does with its
file reader, and decodes the online-motion fields of line headers, as
getOnlineMotion does.

Conventions: line indices within a cycle (slot_line) and global line
numbers are one-based, as in MATLAB. Cycle indices are zero-based. Pixel IDs
are one-based and row-major over the DMD ((row - 1) * n_cols + col).

Samples behind the DMD curtain
------------------------------
The acquisition software blanks the DMD mirrors outside the acquisition
path's curtain (dmdCurtain, fractions of the DMD width, sheared per DMD
row by the DMD's lineShear). The blanking is fixed on the DMD, while the
online motion correction moves the pattern by each line's offsets, and the
DMD has no motion padding in x. A raster superpixel that the x offset moves
behind the curtain is still sampled, but receives no light: its samples are
valid and near 0. :func:`unlit_samples` finds them with the software's own
mask (before it is rounded to DMD mask blocks): the mirror at zero-based
column m and row r is lit when c1 + 1/N <= m/(N - 1) - shear[r]/N
<= c2 - 1/N (N DMD columns), and a sample of the pixel at zero-based
(row, col) on a line with online offsets (x, y) sits at m = col +
x, r = row + y (the header's x, the y on the DMD).
:func:`read_raster_samples` (mask_unlit=True) marks them invalid, so
that frames give them no weight.

Pixels left out of a recording
------------------------------
A file ``raster_exclusion.h5`` (:data:`EXCLUSION_FILE`) in the folder of a
recording's ``.dat`` files lists DMD pixels that are to be left out of it
(:func:`raster_exclusion`). :func:`raster_layout` drops their slots, as it
drops the integration superpixels, so no reader of the recording gets their
samples: they are in no frame, do not count for the registration window or
the motion estimate, and are not imaged in the registered movie or anything
made from it.
"""

import dataclasses
import hashlib
import logging
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from numpy.typing import ArrayLike

from .slap2 import Slap2Reader, open_slap2_file

log = logging.getLogger(__name__)

INVALID_SAMPLE = -32768
"""Raw value marking a sample the acquisition did not record."""

EXCLUSION_FILE = "raster_exclusion.h5"
"""Name of the file, in the folder of a recording's ``.dat`` files, that
lists DMD pixels to leave out (:func:`raster_exclusion`)."""

_DMD_NAME = re.compile(r"DMD(\d+)", re.IGNORECASE)

_PLACEHOLDER_Z = -10203
"""First entry of slap2_utils fastZs for old-format metadata."""


@dataclass(frozen=True)
class RasterLayout:
    """Where every raster sample of a SLAP2 recording lies in its files.

    Attributes
    ----------
    files : tuple of str
        Data files in cycle order (several for CYCLE-split recordings).
    file_cycles : ndarray of int
        Number of cycles in each file.
    file_offset_words : ndarray of int
        Word (int16) offset of the first cycle in each file.
    words_per_cycle : int
        Words per cycle, identical in every file.
    lines_per_cycle : int
        Lines per cycle (P).
    n_rows, n_cols : int
        DMD image rows (dmdPixelsPerColumn) and columns
        (dmdPixelsPerRow).
    num_channels : int
        Recorded channels.
    line_period_s : float
        Line period from the metadata file.
    line_header_bytes : int
        Size of each line header.
    line_header_words : ndarray of int
        Zero-based word offset of each line's header within a cycle.
    row_base : ndarray of int
        Zero-based word offset of each line's samples within a cycle.
    n_per_channel : ndarray of int
        Samples per channel on each line.
    line_fast_z : ndarray of int
        Fast-z plane index (one-based, 0 for none) of each line.
    fast_zs : ndarray of float
        Fast-z positions of the planes.
    slot_line : ndarray of int
        One-based line index of each raster slot.
    slot_pos : ndarray of int
        Zero-based position of each raster slot within its line's samples.
    slot_pixel : ndarray of int
        One-based DMD pixel ID of each raster slot.
    dmd_curtain : ndarray of float, optional
        [c1, c2]: the acquisition path's curtain (dmdCurtain) as
        fractions of the DMD width; mirrors outside it are blanked. None when
        the metadata do not record it (no sample is then taken as unlit).
    line_shear : ndarray of float, optional
        Shear of each DMD row in pixels (the DMD's lineShear), which the
        curtain follows; zeros when the metadata do not record it.
    exclusion : str
        Digest of the exclusion mask applied (:func:`raster_exclusion`);
        empty when no pixel was to be left out.
    n_excluded : int
        Raster pixels of the recording that were left out.
    """

    files: tuple[str, ...]
    file_cycles: np.ndarray
    file_offset_words: np.ndarray
    words_per_cycle: int
    lines_per_cycle: int
    n_rows: int
    n_cols: int
    num_channels: int
    line_period_s: float
    line_header_bytes: int
    line_header_words: np.ndarray
    row_base: np.ndarray
    n_per_channel: np.ndarray
    line_fast_z: np.ndarray
    fast_zs: np.ndarray
    slot_line: np.ndarray
    slot_pos: np.ndarray
    slot_pixel: np.ndarray
    dmd_curtain: np.ndarray | None = None
    line_shear: np.ndarray | None = None
    exclusion: str = ""
    n_excluded: int = 0

    @property
    def num_cycles(self) -> int:
        """Total number of cycles over all files."""
        return int(np.sum(self.file_cycles))

    @property
    def total_lines(self) -> int:
        """Total number of lines over all files."""
        return self.num_cycles * self.lines_per_cycle


def _line_ids(ids: ArrayLike, n_samples: int) -> np.ndarray:
    """Superpixel IDs of one line, checked against its sample count.

    slap2_utils decodes an empty MATLAB array of the parse plan as its
    dimensions ([0, 1]); a line without samples has no superpixels.

    Returns
    -------
    np.ndarray
        The superpixel IDs as a flat int64 array; empty when the line has no samples.

    Raises
    ------
    ValueError
        If the number of superpixel IDs differs from the line's sample count.
    """
    ids = np.asarray(ids).ravel().astype(np.int64)
    if n_samples == 0:
        return ids[:0]
    if ids.size != n_samples:
        raise ValueError(
            f"parse plan lists {ids.size} superpixels for a line with "
            f"{n_samples} samples per channel"
        )
    return ids


def _data_files(reader: Slap2Reader) -> list:
    """List the DataFile objects of a reader, in cycle order.

    Returns
    -------
    list
        The reader's hDataFiles, or the reader itself as a one-element list when it
        has none.
    """
    return list(getattr(reader, "hDataFiles", None) or [reader])


def _text(value: object) -> str:
    """Decode a metadata string; slap2_utils gives some as character codes.

    Returns
    -------
    str
        The decoded string; empty when value is None.
    """
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    return "".join(chr(int(c)) for c in np.asarray(value).ravel())


def _dmd_curtain(meta: object, n_rows: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read the acquisition path's curtain and its DMD's line shear.

    Returns (None, None) when the metadata do not record a curtain;
    the shear is zeros when the DMD's lineShear is missing or does not
    have one value per DMD row.

    Returns
    -------
    curtain : np.ndarray or None
        The two-element dmdCurtain of the acquisition path, or None when not recorded.
    shear : np.ndarray or None
        The DMD line shear with one value per DMD row, or None when curtain is None.
    """
    config = {}
    for device in getattr(meta, "machineConfiguration", None) or []:
        if isinstance(device, dict):
            config[_text(device.get("instanceName"))] = device.get("configuration") or {}
    path = config.get(_text(getattr(meta, "acquisitionPathName", "")))
    if not isinstance(path, dict) or "dmdCurtain" not in path:
        return None, None
    curtain = np.asarray(path["dmdCurtain"], dtype=np.float64).ravel()
    if curtain.size != 2 or not np.all(np.isfinite(curtain)):
        return None, None
    dmd = config.get(_text(path.get("hDmd")), {})
    shear = np.asarray(
        dmd.get("lineShear", []) if isinstance(dmd, dict) else [],
        dtype=np.float64,
    ).ravel()
    if shear.size != n_rows or not np.all(np.isfinite(shear)):
        shear = np.zeros(n_rows)
    return curtain, shear


_EXCLUSIONS: dict = {}  # (file, size, mtime, DMD) -> (mask or None, digest)


def raster_exclusion(path: str | Path) -> tuple[np.ndarray | None, str]:
    """Return the DMD pixels that are to be left out of a recording.

    They are listed in :data:`EXCLUSION_FILE` in the folder of the .dat
    file, as that folder is given (a folder of links to the recordings has
    its own): a dataset DMD<n>/mask, rows x cols of the DMD, nonzero
    where a pixel is left out, for the DMD that the file's name names
    (..._DMD1-TRIAL000001.dat).

    Parameters
    ----------
    path : str or Path
        A .dat file.

    Returns
    -------
    mask : ndarray of bool, (rows, cols), or None
        None without the file, without a mask for this DMD, or when the
        mask leaves nothing out.
    digest : str
        The first 16 hexadecimal digits of the SHA-256 of the mask (shape
        and packed bits), which registration records with its outputs;
        empty without a mask.

    Raises
    ------
    ValueError
        If the file is there and the recording's name does not name a DMD.
    """
    path = Path(path)
    file = path.parent / EXCLUSION_FILE
    try:
        st = file.stat()
    except OSError:
        return None, ""
    dmd = _DMD_NAME.search(path.name)
    if dmd is None:
        raise ValueError(
            f"{file} lists pixels to leave out, but the name of {path.name} "
            "does not say which DMD it is"
        )
    key = (str(file), st.st_size, st.st_mtime_ns, int(dmd.group(1)))
    if key not in _EXCLUSIONS:
        mask, digest = None, ""
        with h5py.File(file, "r") as f:
            name = f"DMD{key[3]}/mask"
            if name in f:
                mask = np.asarray(f[name][()]) != 0
        if mask is not None and mask.any():
            h = hashlib.sha256(repr(mask.shape).encode())
            h.update(np.packbits(mask).tobytes())
            digest = h.hexdigest()[:16]
        else:
            mask = None
        while len(_EXCLUSIONS) > 16:
            _EXCLUSIONS.pop(next(iter(_EXCLUSIONS)))
        _EXCLUSIONS[key] = (mask, digest)
    return _EXCLUSIONS[key]


def exclude_pixels(layout: RasterLayout, mask: np.ndarray, digest: str = "") -> RasterLayout:
    """Return a layout without the slots of the DMD pixels in a mask.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.
    mask : ndarray of bool, (n_rows, n_cols)
        True where a pixel is left out.
    digest : str
        What the layout records as its exclusion (default: none given).

    Returns
    -------
    RasterLayout
        The same recording with fewer slots; n_excluded counts the
        raster pixels it lost.

    Raises
    ------
    ValueError
        If the mask is not the DMD's size.
    """
    mask = np.asarray(mask, bool)
    if mask.shape != (layout.n_rows, layout.n_cols):
        raise ValueError(
            f"the exclusion mask is {mask.shape}, the DMD {(layout.n_rows, layout.n_cols)}"
        )
    out = mask.ravel()[layout.slot_pixel - 1]
    keep = ~out
    return dataclasses.replace(
        layout,
        slot_line=layout.slot_line[keep],
        slot_pos=layout.slot_pos[keep],
        slot_pixel=layout.slot_pixel[keep],
        exclusion=digest,
        n_excluded=int(np.unique(layout.slot_pixel[out]).size),
    )


def raster_layout(path: str | Path) -> RasterLayout:
    """Read the raster sample layout of a SLAP2 recording.

    Parameters
    ----------
    path : str or Path
        A .dat file; CYCLE-split recordings are opened as one recording,
        as open_slap2_file does.

    Returns
    -------
    RasterLayout
        The layout; only raster superpixels (IDs within the DMD) are listed,
        as with getImage(..., spTypeFlag = 1), and without the pixels that the
        recording's folder says to leave out (:func:`raster_exclusion`).

    Raises
    ------
    ValueError
        If the recording has interleaved channels, or if its files differ in layout.
    """
    layout = _read_layout(path)
    mask, digest = raster_exclusion(path)
    if mask is None:
        return layout
    total = np.unique(layout.slot_pixel).size
    layout = exclude_pixels(layout, mask, digest)
    log.info(
        "%s: %d of %d raster pixels left out (%s, mask %s)",
        Path(path).name,
        layout.n_excluded,
        total,
        EXCLUSION_FILE,
        digest,
    )
    return layout


def _read_layout(path: str | Path) -> RasterLayout:
    """Return the layout of a recording as its files give it.

    Returns
    -------
    RasterLayout
        The layout with every raster pixel.

    Raises
    ------
    ValueError
        If the recording has interleaved channels, or if its files differ in layout.
    """
    reader = open_slap2_file(path)
    files = _data_files(reader)
    first = files[0]
    hdr = first.header
    p = int(hdr["linesPerCycle"])
    n_cols = int(hdr["dmdPixelsPerRow"])
    n_rows = int(hdr["dmdPixelsPerColumn"])
    n_ch = int(hdr["numChannels"])
    if int(hdr.get("channelsInterleave", 0)):
        raise ValueError("only deinterleaved SLAP2 data are supported")
    header_idx = np.asarray(first.lineHeaderIdxs, dtype=np.int64)
    start_idx = np.asarray(first.lineDataStartIdxs, dtype=np.int64)
    n_elem = np.asarray(first.lineDataNumElements, dtype=np.int64)
    n_per_ch = n_elem // n_ch
    words = int(hdr["bytesPerCycle"]) // 2
    for df in files[1:]:
        if int(df.header["bytesPerCycle"]) // 2 != words or not np.array_equal(
            np.asarray(df.lineDataStartIdxs), start_idx
        ):
            raise ValueError("the files of a recording differ in layout")
    slot_line, slot_pos, slot_pixel = [], [], []
    n_px = n_rows * n_cols
    for line in range(1, p + 1):
        ids = _line_ids(first.lineSuperPixelIDs[line - 1], n_per_ch[line - 1])
        pix = ids + 1
        sel = np.flatnonzero(pix <= n_px)
        slot_line.append(np.full(sel.size, line, dtype=np.int64))
        slot_pos.append(sel.astype(np.int64))
        slot_pixel.append(pix[sel])
    fast_zs = np.asarray(first.fastZs, dtype=np.float64).ravel()
    if fast_zs.size and fast_zs[0] == _PLACEHOLDER_Z:
        fast_zs = fast_zs[1:]
    curtain, shear = _dmd_curtain(first.metaData, n_rows)
    return RasterLayout(
        files=tuple(str(df.datFileName) for df in files),
        file_cycles=np.array([int(df.numCycles) for df in files]),
        file_offset_words=np.array([int(df.header["firstCycleOffsetBytes"]) // 2 for df in files]),
        words_per_cycle=words,
        lines_per_cycle=p,
        n_rows=n_rows,
        n_cols=n_cols,
        num_channels=n_ch,
        line_period_s=float(first.metaData.linePeriod_s),
        line_header_bytes=int(hdr["lineHeaderSizeBytes"]),
        line_header_words=header_idx - header_idx[0],
        row_base=start_idx - header_idx[0],
        n_per_channel=n_per_ch,
        line_fast_z=np.asarray(first.lineFastZIdxs).astype(np.int64),
        fast_zs=fast_zs,
        slot_line=np.concatenate(slot_line),
        slot_pos=np.concatenate(slot_pos),
        slot_pixel=np.concatenate(slot_pixel),
        dmd_curtain=curtain,
        line_shear=shear,
    )


def _file_spans(layout: RasterLayout, c0: int, c1: int) -> Iterator[tuple[int, int, int, int]]:
    """Yield (file index, first local cycle, count, output offset).

    Yields
    ------
    file : int
        Index of the file.
    first : int
        First cycle to read, local to the file.
    count : int
        Number of cycles to read from the file.
    offset : int
        Offset of those cycles in the output.
    """
    ends = np.cumsum(layout.file_cycles)
    starts = ends - layout.file_cycles
    for f, (s, e) in enumerate(zip(starts, ends)):
        lo, hi = max(c0, s), min(c1, e)
        if lo < hi:
            yield f, int(lo - s), int(hi - lo), int(lo - c0)


def read_raster_samples(
    layout: RasterLayout,
    cycles: tuple[int, int],
    slots: np.ndarray | None = None,
    chunk_cycles: int = 256,
    mask_unlit: bool = False,
) -> np.ndarray:
    """Read raw raster samples of a range of cycles.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.
    cycles : (int, int)
        Zero-based cycle range [c0, c1).
    slots : ndarray of int, optional
        Raster slots to read (default: all).
    chunk_cycles : int
        Cycles read from a file at a time, bounding temporary memory.
    mask_unlit : bool
        Set the samples taken behind the DMD curtain (see
        :func:`unlit_samples`) to INVALID_SAMPLE in every channel, so
        that frames formed from them give them no weight. Default: the raw
        values.

    Returns
    -------
    ndarray of int16
        Samples, shaped (channels, slots, cycles).

    Raises
    ------
    ValueError
        If the cycle range is not within the recording.
    """
    c0, c1 = int(cycles[0]), int(cycles[1])
    if not 0 <= c0 <= c1 <= layout.num_cycles:
        raise ValueError(f"cycle range {cycles} outside the recording")
    if slots is None:
        slots = np.arange(layout.slot_line.size)
    lines = layout.slot_line[slots] - 1
    word = [
        layout.row_base[lines] + ch * layout.n_per_channel[lines] + layout.slot_pos[slots]
        for ch in range(layout.num_channels)
    ]
    out = np.empty((layout.num_channels, slots.size, c1 - c0), dtype=np.int16)
    wpc = layout.words_per_cycle
    for f, local, count, dst in _file_spans(layout, c0, c1):
        mm = np.memmap(
            layout.files[f],
            dtype=np.int16,
            mode="r",
            offset=2 * int(layout.file_offset_words[f]),
            shape=(int(layout.file_cycles[f]), wpc),
        )
        for a in range(0, count, chunk_cycles):
            b = min(count, a + chunk_cycles)
            block = np.asarray(mm[local + a : local + b])
            for ch in range(layout.num_channels):
                out[ch, :, dst + a : dst + b] = block[:, word[ch]].T
        del mm
    if mask_unlit:
        s, c = unlit_samples(layout, (c0, c1), slots)
        out[:, s, c] = INVALID_SAMPLE
        if s.size:
            log.debug(
                "%d samples of %d slots in cycles %d-%d are behind the DMD curtain",
                s.size,
                np.unique(s).size,
                c0,
                c1 - 1,
            )
    return out


def read_line_offsets(
    layout: RasterLayout, lines: Sequence[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Online-motion offsets recorded in the headers of given lines.

    Line header layout (bytes): 20-21 xOffset_pix (int16), 22-23
    yOffset_pix (int16), 32-35 zOffset_um (float32, present only
    when headers are longer than 32 bytes; 0 otherwise).

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.
    lines : sequence of int
        One-based global line numbers.

    Returns
    -------
    x, y, z : ndarray of float
        Offsets of each line, as GIAnT-MATLAB getOnlineMotion returns.

    Raises
    ------
    ValueError
        If a line number is not within the recording.
    """
    lines = np.asarray(lines, dtype=np.int64).ravel()
    p = layout.lines_per_cycle
    if lines.size and (lines.min() < 1 or lines.max() > layout.total_lines):
        raise ValueError("line numbers outside the recording")
    cyc = (lines - 1) // p
    li = (lines - 1) % p
    x = np.full(lines.size, np.nan)
    y = np.full(lines.size, np.nan)
    z = np.zeros(lines.size)
    ends = np.cumsum(layout.file_cycles)
    starts = ends - layout.file_cycles
    for f in range(len(layout.files)):
        sel = np.flatnonzero((cyc >= starts[f]) & (cyc < ends[f]))
        if sel.size == 0:
            continue
        byte = 2 * (
            layout.file_offset_words[f]
            + (cyc[sel] - starts[f]) * layout.words_per_cycle
            + layout.line_header_words[li[sel]]
        )
        mm = np.memmap(layout.files[f], dtype=np.uint8, mode="r")
        raw = mm[byte[:, None] + np.arange(min(40, layout.line_header_bytes))]
        del mm
        x[sel] = raw[:, 20:22].copy().view(np.int16).ravel()
        y[sel] = raw[:, 22:24].copy().view(np.int16).ravel()
        if layout.line_header_bytes > 32:
            z[sel] = raw[:, 32:36].copy().view(np.float32).ravel()
    return x, y, z


def lit_mirrors(layout: RasterLayout, rows: ArrayLike, cols: ArrayLike) -> np.ndarray:
    """Whether the DMD curtain leaves mirrors lit.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout, with dmd_curtain set.
    rows, cols : array_like of int
        Zero-based DMD rows and columns (broadcast together); rows outside
        the DMD take the shear of the nearest row.

    Returns
    -------
    ndarray of bool
        True where c1 + 1/N <= col/(N - 1) - shear[row]/N <= c2 - 1/N,
        the acquisition software's curtain mask before it is rounded to DMD
        mask blocks (N DMD columns).
    """
    n = layout.n_cols
    c1, c2 = (float(v) for v in layout.dmd_curtain)
    shear = layout.line_shear
    if shear is None:
        shear = np.zeros(layout.n_rows)
    rows = np.clip(np.asarray(rows, dtype=np.int64), 0, layout.n_rows - 1)
    frac = np.asarray(cols, dtype=np.int64) / (n - 1) - shear[rows] / n
    return (frac >= c1 + 1 / n) & (frac <= c2 - 1 / n)


def unlit_samples(
    layout: RasterLayout,
    cycles: tuple[int, int],
    slots: np.ndarray | None = None,
    block_slots: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Raster samples that the online offsets put behind the DMD curtain.

    A sample of the pixel at zero-based (row, col) on a line with
    online offsets (x, y) was taken through the mirror at (row + y,
    col + x); it is unlit where :func:`lit_mirrors` is False there. x is
    the header's (it reaches the DMD on the line whose header first records
    it); y is the one on the DMD, which switches 2-6 lines before the
    header records it (y_eff of
    :func:`giant_python.registration.compensation.line_offsets`). y only
    selects the row's shear.

    Parameters
    ----------
    layout : RasterLayout
        The recording's layout.
    cycles : (int, int)
        Zero-based cycle range [c0, c1).
    slots : ndarray of int, optional
        Raster slots (default: all).
    block_slots : int
        Slots near the curtain tested at a time, bounding temporary memory.

    Returns
    -------
    slot, cycle : ndarray of int
        Positions in slots and cycles relative to c0 of the unlit
        samples; empty when the layout records no curtain.
    """
    empty = np.zeros(0, dtype=np.int64)
    c0, c1 = int(cycles[0]), int(cycles[1])
    if slots is None:
        slots = np.arange(layout.slot_line.size)
    slots = np.asarray(slots, dtype=np.int64)
    if layout.dmd_curtain is None or c1 <= c0 or slots.size == 0:
        return empty, empty
    from ..registration.compensation import Y_LEAD, dmd_y

    p = layout.lines_per_cycle
    # the cycles' headers and a margin for the lead of y switches: the y on
    # the DMD is exact on the cycles' lines, as from line_offsets
    pad = max(Y_LEAD) + 1
    lo = max(1, c0 * p + 1 - pad)
    hi = min(layout.total_lines, c1 * p + pad)
    x, y, _ = read_line_offsets(layout, np.arange(lo, hi + 1))
    x, y = x.astype(np.int64), y.astype(np.int64)
    switch = np.flatnonzero((np.diff(x) != 0) | (np.diff(y) != 0)) + 2
    y = dmd_y(x, y, switch, Y_LEAD)
    a = c0 * p + 1 - lo
    x = x[a : a + (c1 - c0) * p].reshape(c1 - c0, p)
    y = y[a : a + (c1 - c0) * p].reshape(c1 - c0, p)
    rows = (layout.slot_pixel[slots] - 1) // layout.n_cols
    cols = (layout.slot_pixel[slots] - 1) % layout.n_cols
    lines = layout.slot_line[slots] - 1
    # lit columns of every DMD row (an interval: the mask is monotonic in
    # the column); a slot whose columns stay inside all rows' intervals at
    # its line's extreme x offsets is lit throughout
    grid = lit_mirrors(
        layout,
        np.arange(layout.n_rows)[:, None],
        np.arange(layout.n_cols)[None, :],
    )
    if grid.any(1).all():
        lo = int(np.max(np.argmax(grid, 1)))
        hi = int(np.min(layout.n_cols - 1 - np.argmax(grid[:, ::-1], 1)))
    else:  # a row without lit mirrors: test every slot
        lo, hi = layout.n_cols, -1
    near = np.flatnonzero((cols + x.min(0)[lines] < lo) | (cols + x.max(0)[lines] > hi))
    out_s, out_c = [], []
    for a in range(0, near.size, block_slots):
        idx = near[a : a + block_slots]
        lit = lit_mirrors(
            layout,
            rows[idx][:, None] + y[:, lines[idx]].T,
            cols[idx][:, None] + x[:, lines[idx]].T,
        )
        s, c = np.nonzero(~lit)
        out_s.append(idx[s])
        out_c.append(c)
    if not out_s:
        return empty, empty
    return np.concatenate(out_s), np.concatenate(out_c)

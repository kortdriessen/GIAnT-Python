"""``giant annotate-raster``: draw the ROIs of a raster session in the browser.

giant annotate-raster TRIAL_TABLE reads a registered raster session's
alignment files (:mod:`.session`), serves http://127.0.0.1:8791 (one
page, :data:`PAGE`) and writes <savedr>/annotations/annotations.h5
(:mod:`.files`) whenever the page changes something:

* **the image**: the session's mean image (all good trials, or a range of
  trials), one trial's mean image, or a trial relative to the session;
  either channel or both, with zoom, pan, gain and gamma;
* **ROIs**: polygons drawn by clicking corners or by dragging freehand:
  somata (no sources are seeded inside; SILo extracts a trace) and plain
  ROIs (a trace);
* **trials**: a timeline of every trial's brightness, match to the session
  template, sharpness, motion, discarded frames and online z, which points
  out the trials that look unusual.

API (used by the page): GET /api/meta; /api/pixels?path= (uint32
flat canvas indices of the path's imaged pixels); ``/api/image?path=&kind=
session|range|trial&trial=&first=&last=`` (float32 channels x pixels
at those pixels, shape in X-Shape; path and trials one-based);
/api/coverage?path= (uint8 per imaged pixel: the share of the session
image's trials that imaged it, 255 = all); /api/traces?path=&trial=
(JSON); /api/browse?dir=&find=1 (a
folder's subfolders and trial tables, for the Open dialog); POST
/api/state (JSON state and its revision; answers the new revision,
cleaned state and each path's soma brightness), /api/open
({"table": path}; answers the new session's meta) and /api/close.
Each POST includes the session ID from /api/meta.

giant annotate-raster without a table starts with the Open dialog, and
the page's Open button switches sessions, so that several acquisitions can
be annotated one after another without restarting.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import numpy as np
import numpy.typing as npt

from ..spine.view.server import _bracket, _Server6, allowed_hosts
from ..spine.view.server import _Handler as _BaseHandler
from .files import _read_state_and_labels, anchor_stems, write_annotations
from .session import MOTION_SD_FLAG, STAT_NAMES, AnnotatorSession, PathData
from .state import clean_state, polygon_mask

PAGE = Path(__file__).with_name("page.html")
DEFAULT_PORT = 8791


def _round(a: npt.ArrayLike, nd: int = 4) -> list:
    """Return an array as a list rounded to nd decimals.

    NaN stays NaN; the handler sends it as null.

    Parameters
    ----------
    a : array_like
        The values.
    nd : int
        Decimals to round to.

    Returns
    -------
    list
        The rounded values as nested lists.
    """
    return np.round(np.asarray(a, np.float64), nd).tolist()


#: Folders the search for trial tables does not enter.
SKIP_DIRS = frozenset({
    "motion_correction",
    "source_extraction",
    "annotations",
    "cache",
    "raw_dat",
    "ref",
    "__pycache__",
})
FIND_DEPTH, FIND_LIMIT, FIND_SECONDS = 5, 300, 8.0


def session_label(table: str | Path) -> str:
    """Return a short name for a session.

    It is the last two folders above its table
    (<acquisition>/<output folder>).

    Parameters
    ----------
    table : str or Path
        The session's trial table.

    Returns
    -------
    str
        The folder names joined by /.
    """
    parts = Path(table).resolve().parent.parts[-2:]
    return "/".join(p for p in parts if p not in ("/", ""))


def _table_entry(path: Path, base: Path) -> dict:
    """Return a trial table for the page's list.

    The entry says where the table is and whether its
    folder already holds annotations.

    Parameters
    ----------
    path : Path
        The trial table.
    base : Path
        The folder the table is shown relative to, if it is below it.

    Returns
    -------
    dict
        path, name (relative to base where possible) and annotated.
    """
    try:
        shown = str(path.relative_to(base))
    except ValueError:
        shown = str(path)
    return {
        "path": str(path),
        "name": shown,
        "annotated": (path.parent / "annotations" / "annotations.h5").exists(),
    }


def browse(directory: str | Path | None, find: bool = False) -> dict:
    """List what the page's Open dialog shows for a folder.

    Parameters
    ----------
    directory : str or Path
        The folder (~ is expanded; a file gives its folder).
    find : bool
        Also search the folders below it for trial tables (at most
        :data:`FIND_DEPTH` levels, :data:`FIND_LIMIT` tables and
        :data:`FIND_SECONDS`; folders named in :data:`SKIP_DIRS` and hidden
        folders are not entered).

    Returns
    -------
    dict
        dir, parent (None at the root), dirs (subfolder names),
        tables (trial_table*.h5 in the folder) and, with find,
        found and truncated; each table as path, name and
        annotated.

    Raises
    ------
    ValueError
        If the folder does not exist or cannot be read.
    """
    d = Path(str(directory or ".")).expanduser()
    d = d.parent if d.is_file() else d
    try:
        d = d.resolve()
        entries = sorted(os.scandir(d), key=lambda e: e.name.lower())
    except OSError as e:
        raise ValueError(f"cannot read {d}: {e.strerror or e}") from e
    dirs, tables = [], []
    for e in entries:
        try:
            if e.is_dir():
                if not e.name.startswith("."):
                    dirs.append(e.name)
            elif e.name.startswith("trial_table") and e.name.endswith(".h5"):
                tables.append(_table_entry(Path(e.path), d))
        except OSError:
            continue
    out = {
        "dir": str(d),
        "parent": None if d.parent == d else str(d.parent),
        "dirs": dirs,
        "tables": tables,
    }
    if find:
        found, truncated, t0 = [], False, time.time()
        for root, subdirs, names in os.walk(d):
            depth = len(Path(root).relative_to(d).parts)
            subdirs[:] = sorted(
                x
                for x in subdirs
                if depth < FIND_DEPTH and x not in SKIP_DIRS and not x.startswith(".")
            )
            for name in sorted(names):
                if name.startswith("trial_table") and name.endswith(".h5"):
                    found.append(_table_entry(Path(root) / name, d))
            if len(found) >= FIND_LIMIT or time.time() - t0 > FIND_SECONDS:
                truncated = True
                break
        out["found"], out["truncated"] = found[:FIND_LIMIT], truncated
    return out


class AnnotatorStore:
    """A session, its annotations and their file.

    Parameters
    ----------
    session : AnnotatorSession
        The registered session.
    annotations : str or Path, optional
        The file to read and write (default
        <savedr>/annotations/annotations.h5).
    label : str
        Session label for the page.
    """

    def __init__(
        self,
        session: AnnotatorSession,
        annotations: str | Path | None = None,
        label: str = "",
    ) -> None:
        """Build every path's data and read an existing file.

        Raises
        ------
        ValueError
            If no imaging path has a readable alignment file.
        """
        self.session = session
        self.file = Path(annotations or session.savedr / "annotations" / "annotations.h5")
        self.label = label or session_label(session.table_path)
        anchors = anchor_stems(self.file, session.n_paths)
        self.paths = []
        for d in range(session.n_paths):
            t0 = time.time()
            self.paths.append(session.path(d, anchors[d]))
            p = self.paths[-1]
            if p is None:
                print(f"  path {d + 1}: no readable alignment file", flush=True)
                continue
            print(
                f"  path {d + 1}: {int(p.present.sum())} trials, "
                f"{p.idx.size} imaged pixels, {time.time() - t0:.1f} s",
                flush=True,
            )
        if not any(p is not None for p in self.paths):
            raise ValueError("no imaging path has a readable alignment file")
        self.had_file = self.file.exists()
        self.state, self.reserved_labels = _read_state_and_labels(self.file, session)
        self.state_revision = 0
        self.saved = ""
        self._lock = threading.Lock()

    def meta(self) -> dict:
        """Return what the page needs once.

        That is the session, its paths' statistics
        and the current state.

        Returns
        -------
        dict
            The page's metadata: label, table, file, had_file, saved,
            n_trials, start_min, motion_sd_flag, paths (one entry per
            path), reserved_labels, state and state_revision.
        """
        s = self.session
        paths = []
        for d, p in enumerate(self.paths):
            if p is None:
                paths.append({"path": d + 1, "unavailable": True})
                continue
            origins = np.unique(
                (p.frame_offset - p.frame_offset[p.anchor])[p.present],
                axis=0,
            )
            paths.append({
                "path": d + 1,
                "rows": p.shape[0],
                "cols": p.shape[1],
                "channels": p.n_channels,
                "anchor": p.anchor + 1,
                "anchor_fn": p.stems[p.anchor],
                "edit_bounds": [
                    *(-p.frame_offset[p.anchor][::-1]).tolist(),
                    *p.frame_shape[p.anchor][::-1].tolist(),
                ],
                "present": p.present.astype(int).tolist(),
                "failed": p.failed.astype(int).tolist(),
                "good": p.good.astype(int).tolist(),
                "stems": p.stems,
                "stats": {k: _round(p.stats[k]) for k in STAT_NAMES},
                "match_thresh": round(float(p.match_thresh), 4),
                "scale": _round(p.scale, 5),
                "chunks": [[a + 1, b + 1] for a, b in s.chunks(d)],
                "max_shift": int(np.abs(origins).max()),
                "soma": self.soma(d),
            })
        return {
            "label": self.label,
            "table": str(s.table_path),
            "file": str(self.file),
            "had_file": self.had_file,
            "saved": self.saved,
            "n_trials": s.n_trials,
            "start_min": _round(s.start_min, 3),
            "motion_sd_flag": MOTION_SD_FLAG,
            "paths": paths,
            "reserved_labels": self.reserved_labels,
            "state": self.state,
            "state_revision": self.state_revision,
        }

    def image(self, d: int, kind: str, q: dict) -> np.ndarray:
        """Return an image of zero-based path d at its imaged pixels.

        Parameters
        ----------
        d : int
            Zero-based path.
        kind : {'session', 'range', 'trial'}
            The mean over the path's good trials; the mean over the
            present trials first..last; or trial trial's mean
            image.
        q : dict
            The request's other parameters (one-based trials).

        Returns
        -------
        ndarray of float32, (channels, pixels)
            Values at the path's imaged pixels (:meth:`pixels`).

        Raises
        ------
        ValueError
            If the path is not available, the trial does not exist or kind is
            unknown.
        """
        p = self._available_path(d)
        n = p.n_trials
        if kind == "trial":
            t = int(q["trial"]) - 1
            if not 0 <= t < n:
                raise ValueError(f"no trial {t + 1}")
            return p.vals[t].T
        if kind == "session":
            return p.mean_values().T
        if kind == "range":
            first = max(0, int(q.get("first", 1)) - 1)
            last = max(0, min(n, int(q.get("last", n))))
            sel = np.zeros(n, bool)
            sel[first:last] = True
            return p.mean_values(sel).T
        raise ValueError(f"unknown image kind {kind!r}")

    def coverage(self, d: int) -> np.ndarray:
        """Return how many of the session image's trials imaged each pixel.

        The pixels are those of
        zero-based path d: uint8 per imaged pixel, 255 = every good
        trial. SILo seeds sources only where every valid trial was
        imaged.

        Parameters
        ----------
        d : int
            Zero-based path.

        Returns
        -------
        np.ndarray
            uint8 per imaged pixel, the share of the trials that imaged it (255 = every
            good trial).

        Raises
        ------
        ValueError
            If the path has no readable alignment file.
        """  # noqa: DOC502
        p = self._available_path(d)
        sel = p.good if p.good.any() else p.present
        frac = np.isfinite(p.vals[sel]).all(2).mean(0)
        return np.floor(frac * 255).astype(np.uint8)

    def pixels(self, d: int) -> np.ndarray:
        """Return flat canvas indices (row-major) of zero-based path d's imaged pixels.

        These are the pixels :meth:`image` gives values for.

        Parameters
        ----------
        d : int
            Zero-based path.

        Returns
        -------
        np.ndarray
            uint32 canvas indices.

        Raises
        ------
        ValueError
            If the path has no readable alignment file.
        """  # noqa: DOC502
        return self._available_path(d).idx.astype(np.uint32)

    def _available_path(self, d: int) -> PathData:
        """Return the requested path or explain why it cannot be viewed.

        Parameters
        ----------
        d : int
            Zero-based path.

        Returns
        -------
        PathData
            The path's data.

        Raises
        ------
        ValueError
            If the path has no readable alignment file.
        """
        p = self.paths[d]
        if p is None:
            raise ValueError(f"path {d + 1}: no readable alignment file")
        return p

    def soma(self, d: int) -> dict:
        """Return each trial's brightness inside the path's soma ROIs.

        The brightness is relative
        to its median over good trials: {"ch1": [...], "ch2": [...]}
        (empty without a soma).

        Parameters
        ----------
        d : int
            Zero-based path.

        Returns
        -------
        dict
            {"ch1": [...], "ch2": [...]} per channel and trial, or empty without
            a soma (or for a path without a readable alignment file).
        """
        p = self.paths[d]
        if p is None:
            return {}
        mask = np.zeros(p.shape, bool)
        for roi in self.state["paths"][d]["rois"]:
            if roi["kind"] == "soma":
                mask |= polygon_mask(roi["points"], p.shape)
        if not mask.any():
            return {}
        v = p.mask_values(mask)
        good = p.good if p.good.any() else p.present
        with np.errstate(invalid="ignore", divide="ignore"):
            ref = np.nanmedian(v[good], axis=0)
            v = v / np.where(ref > 0, ref, np.nan)
        return {f"ch{c + 1}": _round(v[:, c]) for c in range(v.shape[1])}

    def set_state(self, obj: dict) -> dict:
        """Take the page's state, write the file and answer what changed.

        Parameters
        ----------
        obj : dict
            The state in canvas coordinates.

        Returns
        -------
        dict
            The cleaned state, its revision, save time and soma brightness.
        """
        s = self.session
        state = clean_state(obj, s.n_paths, reserved_labels=self.reserved_labels)
        for d, p in enumerate(self.paths):
            if p is None:
                state["paths"][d] = {"rois": []}
        with self._lock:
            write_annotations(self.file, s, state)
            self.state = state
            self.state_revision += 1
            self.saved = time.strftime("%H:%M:%S")
        return {
            "state": state,
            "state_revision": self.state_revision,
            "saved": self.saved,
            "file": str(self.file),
            "soma": [self.soma(d) for d in range(s.n_paths)],
        }

    def traces(self, d: int, t: int) -> dict:
        """Return trial t's motion and online offsets on path d, rounded.

        Both d and t are zero-based.

        Parameters
        ----------
        d : int
            Zero-based path.
        t : int
            Zero-based trial.

        Returns
        -------
        dict
            The session's traces of the trial, arrays rounded to 3 decimals as lists.

        Raises
        ------
        ValueError
            If the path has no readable alignment file.
        """  # noqa: DOC502
        self._available_path(d)
        out = self.session.trial_traces(d, t)
        return {k: (_round(v, 3) if isinstance(v, np.ndarray) else v) for k, v in out.items()}


class Hub:
    """The session being annotated, which the page can replace.

    Parameters
    ----------
    store : AnnotatorStore, optional
        The session to start with (none: the page opens its dialog).
    root : str or Path, optional
        Where the page's Open dialog starts (default: the open session's
        folder, else the working directory).
    max_shift, workers, cache
        As :meth:`AnnotatorSession.open`, for sessions opened later.
    """

    def __init__(
        self,
        store: AnnotatorStore | None = None,
        root: str | Path | None = None,
        max_shift: int = 15,
        workers: int = 8,
        cache: bool = True,
    ) -> None:
        """Keep the session and the settings for the next ones."""
        self.store: AnnotatorStore | None = store
        self.root = Path(root).expanduser() if root else None
        self.max_shift, self.workers, self.cache = max_shift, workers, cache
        self._lock = threading.RLock()
        self.session_id = uuid4().hex

    def start_dir(self) -> str:
        """Return the folder the Open dialog shows first.

        Returns
        -------
        str
            The open session's output folder's parent, else the root or the working
            directory.
        """
        store = self.store
        if store is not None:
            return str(store.session.table_path.parent.parent)
        return str((self.root or Path.cwd()).resolve())

    def meta(self) -> dict:
        """Return the open session's :meth:`AnnotatorStore.meta`, or {"empty": True}.

        The dialog's start folder is added.

        Returns
        -------
        dict
            The metadata, with browse (the dialog's start folder) and session_id.
        """
        with self._lock:
            store = self.store
            out = {"empty": True} if store is None else store.meta()
            out["browse"] = self.start_dir()
            out["session_id"] = self.session_id
            return out

    def need(self) -> AnnotatorStore:
        """Return the open session.

        Returns
        -------
        AnnotatorStore
            The open session.

        Raises
        ------
        ValueError
            If no session is open.
        """
        store = self.store
        if store is None:
            raise ValueError("no session is open")
        return store

    def open(self, table: str | Path | None) -> dict:
        """Open another session and answer its meta.

        The one before is dropped; everything it
        changed is already in its file.

        Parameters
        ----------
        table : str or Path
            trial_table.h5 or its folder.

        Returns
        -------
        dict
            The new session's :meth:`meta`.

        Raises
        ------
        ValueError
            If the table is missing, not registered or has no readable
            alignment file.
        """
        path = Path(str(table or "")).expanduser()
        if path.is_dir():
            path = path / "trial_table.h5"
        if not path.is_file():
            raise ValueError(f"no trial table at {path}")
        with self._lock:
            try:
                session = AnnotatorSession.open(
                    path,
                    max_shift=self.max_shift,
                    workers=self.workers,
                    cache=self.cache,
                )
                print(
                    f"reading {session.n_trials} trials x {session.n_paths} "
                    f"paths from {session.moco_dir} ...",
                    flush=True,
                )
                self.store = AnnotatorStore(session)
                self.session_id = uuid4().hex
            except (OSError, KeyError) as e:
                raise ValueError(f"{path}: {e}") from e
        return self.meta()

    def close(self) -> dict:
        """Drop the open session (its file is up to date).

        Returns
        -------
        dict
            The empty hub's :meth:`meta`.
        """
        with self._lock:
            self.store = None
            self.session_id = uuid4().hex
        return self.meta()


class _Handler(_BaseHandler):
    """Answer the annotator page (see the module docstring).

    Requests are
    checked as giant spine view's: a trusted Host only, and writes
    only as JSON from this server's own page.
    """

    hub: Hub

    def do_GET(self) -> None:
        """Route a GET request."""
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}

        def go() -> None:
            """Answer it.

            Raises
            ------
            LookupError
                If the path is not one of the page's.
            """
            if self._untrusted_host():
                self._json({"error": "untrusted Host"}, 403)
                return
            if u.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/meta":
                self._json(self.hub.meta())
            elif u.path == "/api/browse":
                self._json(
                    browse(
                        q.get("dir") or self.hub.start_dir(),
                        q.get("find") == "1",
                    )
                )
            elif u.path == "/api/image":
                img = self.hub.need().image(int(q["path"]) - 1, q.get("kind", "session"), q)
                body = np.ascontiguousarray(img, np.float32).tobytes()
                shape = ",".join(str(n) for n in img.shape)
                self._send(200, body, "application/octet-stream", {"X-Shape": shape})
            elif u.path == "/api/coverage":
                cov = self.hub.need().coverage(int(q["path"]) - 1)
                self._send(200, cov.tobytes(), "application/octet-stream")
            elif u.path == "/api/pixels":
                idx = self.hub.need().pixels(int(q["path"]) - 1)
                self._send(200, idx.tobytes(), "application/octet-stream")
            elif u.path == "/api/traces":
                self._json(self.hub.need().traces(int(q["path"]) - 1, int(q["trial"]) - 1))
            else:
                raise LookupError(u.path)

        self._guard(go)

    def do_POST(self) -> None:
        """Save the page's state, or open or close a session."""
        u = urlparse(self.path)

        def go() -> None:
            """Answer it.

            Raises
            ------
            LookupError
                If the path is not one of the page's POST paths.
            """
            if self._untrusted_host():
                self._json({"error": "untrusted Host"}, 403)
                return
            if u.path not in ("/api/state", "/api/open", "/api/close"):
                raise LookupError(u.path)
            ctype = self.headers.get("Content-Type", "")
            if ctype.split(";")[0].strip().lower() != "application/json":
                self._json({"error": "requests are application/json"}, 415)
                return
            if self._cross_origin():
                self._json({"error": "only from this server's page"}, 403)
                return
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            with self.hub._lock:
                code = 200
                if body.get("session_id") != self.hub.session_id:
                    code = 409
                    result = {"error": "The session changed. Reload this page."}
                elif u.path == "/api/open":
                    result = self.hub.open(body.get("table"))
                elif u.path == "/api/close":
                    result = self.hub.close()
                else:
                    store = self.hub.need()
                    if body.get("state_revision") != store.state_revision:
                        code = 409
                        result = {
                            "error": "Another tab changed this session. Reload this page.",
                            "state_revision": store.state_revision,
                        }
                    else:
                        result = store.set_state(body.get("state"))
            self._json(result, code)

        self._guard(go)


def make_server(
    hub: Hub | AnnotatorStore | None,
    host: str = "127.0.0.1",
    port: int = DEFAULT_PORT,
) -> ThreadingHTTPServer:
    """Build an HTTP server (not started).

    It trusts the loopback names and
    host (every name when bound to all interfaces).

    Parameters
    ----------
    hub : Hub or AnnotatorStore or None
        The sessions to serve: a hub, one session, or none yet.
    host : str
    port : int

    Returns
    -------
    ThreadingHTTPServer
        The server, bound to host and port.
    """
    if not isinstance(hub, Hub):
        hub = Hub(hub)
    handler = type("Handler", (_Handler,), {"hub": hub})
    cls = _Server6 if ":" in host else ThreadingHTTPServer
    srv = cls((host.strip("[]"), port), handler)
    handler.allowed = allowed_hosts(host, srv.server_address[1])
    return srv


def add_arguments(p: argparse.ArgumentParser) -> None:
    """``giant annotate-raster``'s options."""
    p.add_argument(
        "trial_table",
        nargs="?",
        default=None,
        help="trial_table.h5 of a registered raster session (or its "
        "folder); without it the page asks which session to open",
    )
    p.add_argument(
        "--root",
        default=None,
        help="folder the page's Open dialog starts in (default: the open "
        "session's, else the working directory)",
    )
    p.add_argument(
        "--annotations",
        default=None,
        help="annotations.h5 to read and write (default "
        "<savedr>/annotations/annotations.h5, where giant silo looks)",
    )
    p.add_argument(
        "--moco-dir",
        default=None,
        help="registration folder (default <savedr>/motion_correction)",
    )
    p.add_argument(
        "--max-shift",
        type=int,
        default=15,
        help="largest shift between trials searched when their mean "
        "images are aligned, px (default 15)",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=8,
        help="threads reading the alignment files (default 8)",
    )
    p.add_argument(
        "--no-cache",
        action="store_true",
        help="do not keep the aligned mean images in <savedr>/annotations/cache",
    )
    p.add_argument("--label", default="", help="session label on the page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser tab")


def make_hub(args: argparse.Namespace) -> Hub:
    """Build the hub for parsed giant annotate-raster arguments.

    The named session is open, or the hub is empty.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments (see :func:`add_arguments`).

    Returns
    -------
    Hub
        The hub with the named session open, or empty without a trial table.

    Raises
    ------
    ValueError
        If --annotations or --moco-dir is given without a trial table.
    """
    store = None
    if not args.trial_table and (args.annotations or args.moco_dir):
        raise ValueError("--annotations and --moco-dir require a trial table")
    if args.trial_table:
        session = AnnotatorSession.open(
            args.trial_table,
            moco_dir=args.moco_dir,
            max_shift=args.max_shift,
            workers=args.workers,
            cache=not args.no_cache,
        )
        print(
            f"reading {session.n_trials} trials x {session.n_paths} paths "
            f"from {session.moco_dir} ...",
            flush=True,
        )
        store = AnnotatorStore(session, args.annotations, args.label)
    return Hub(store, args.root, args.max_shift, args.workers, not args.no_cache)


def serve(args: argparse.Namespace) -> int:
    """Run giant annotate-raster until interrupted.

    Parameters
    ----------
    args : argparse.Namespace
        The parsed arguments (see :func:`add_arguments`).

    Returns
    -------
    int
        The exit code, 0.
    """
    hub = make_hub(args)
    server = make_server(hub, args.host, args.port)
    url = f"http://{_bracket(args.host)}:{server.server_address[1]}/"
    what = (
        "no session yet: choose one on the page"
        if hub.store is None
        else f"{hub.store.label}: annotations in {hub.store.file}"
    )
    print(f"{what}; serving {url} (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0

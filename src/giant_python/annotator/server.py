"""``giant annotate-raster``: draw ROIs and mark trials in the browser.

``giant annotate-raster TRIAL_TABLE`` reads a registered raster session's
alignment files (:mod:`.session`), serves http://127.0.0.1:8791 (one
page, :data:`PAGE`) and writes ``<savedr>/annotations/annotations.h5``
(:mod:`.files`) whenever the page changes something:

* **the image**: the session's mean image (all good trials, or a range of
  trials), one trial's mean image, or a trial relative to the session;
  either channel or both, with zoom, pan, gain and gamma;
* **ROIs**: polygons drawn by clicking corners or by dragging freehand:
  somata (no sources are seeded inside; SILo extracts a trace), plain
  ROIs (a trace) and exclusion zones;
* **trials**: a timeline of every trial's brightness, match to the session
  template, sharpness, motion, discarded frames and online z, with
  suggestions, and marks (bad on both paths or on one, reasons, a note).

API (used by the page): GET ``/api/meta``; ``/api/pixels?path=`` (uint32
flat canvas indices of the path's imaged pixels); ``/api/image?path=&kind=
session|range|trial&trial=&first=&last=`` (float32 ``channels x pixels``
at those pixels, shape in ``X-Shape``; ``path`` and trials one-based);
``/api/coverage?path=`` (uint8 per imaged pixel: the share of the session
image's trials that imaged it, 255 = all); ``/api/traces?path=&trial=``
(JSON); ``/api/browse?dir=&find=1`` (a
folder's subfolders and trial tables, for the Open dialog); POST
``/api/state`` (JSON ``{"state": ...}``; answers the cleaned state and each
path's soma brightness), ``/api/open`` (``{"table": path}``; answers the
new session's meta) and ``/api/close``.

``giant annotate-raster`` without a table starts with the Open dialog, and
the page's Open button switches sessions, so that several acquisitions can
be annotated one after another without restarting.
"""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..spine.view.server import _bracket
from ..spine.view.server import _Handler as _BaseHandler
from ..spine.view.server import _Server6, allowed_hosts
from .files import anchor_stems, read_state, write_annotations
from .session import MOTION_SD_FLAG, STAT_NAMES, AnnotatorSession
from .state import REASONS, clean_state, excluded_trials, polygon_mask

PAGE = Path(__file__).with_name("page.html")
DEFAULT_PORT = 8791


def _round(a, nd: int = 4) -> list:
    """An array as a list rounded to ``nd`` decimals (NaN stays NaN; the
    handler sends it as null)."""
    return np.round(np.asarray(a, np.float64), nd).tolist()


#: Folders the search for trial tables does not enter.
SKIP_DIRS = frozenset(
    {
        "motion_correction",
        "source_extraction",
        "annotations",
        "cache",
        "raw_dat",
        "ref",
        "__pycache__",
    }
)
FIND_DEPTH, FIND_LIMIT, FIND_SECONDS = 5, 300, 8.0


def session_label(table) -> str:
    """A short name for a session: the last two folders above its table
    (``<acquisition>/<output folder>``)."""
    parts = Path(table).resolve().parent.parts[-2:]
    return "/".join(p for p in parts if p not in ("/", ""))


def _table_entry(path: Path, base: Path) -> dict:
    """A trial table for the page's list: where it is and whether its
    folder already holds annotations."""
    try:
        shown = str(path.relative_to(base))
    except ValueError:
        shown = str(path)
    return {
        "path": str(path),
        "name": shown,
        "annotated": (path.parent / "annotations" / "annotations.h5").exists(),
    }


def browse(directory, find: bool = False) -> dict:  # noqa: C901
    """What the page's Open dialog lists for a folder.

    Parameters
    ----------
    directory : str or Path
        The folder (``~`` is expanded; a file gives its folder).
    find : bool
        Also search the folders below it for trial tables (at most
        :data:`FIND_DEPTH` levels, :data:`FIND_LIMIT` tables and
        :data:`FIND_SECONDS`; folders named in :data:`SKIP_DIRS` and hidden
        folders are not entered).

    Returns
    -------
    dict
        ``dir``, ``parent`` (None at the root), ``dirs`` (subfolder names),
        ``tables`` (``trial_table*.h5`` in the folder) and, with ``find``,
        ``found`` and ``truncated``; each table as ``path``, ``name`` and
        ``annotated``.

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
                if depth < FIND_DEPTH
                and x not in SKIP_DIRS
                and not x.startswith(".")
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
        ``<savedr>/annotations/annotations.h5``).
    label : str
        Session label for the page.
    """

    def __init__(self, session: AnnotatorSession, annotations=None, label=""):
        """Build every path's data and read an existing file."""
        self.session = session
        self.file = Path(
            annotations or session.savedr / "annotations" / "annotations.h5"
        )
        self.label = label or session_label(session.table_path)
        anchors = anchor_stems(self.file, session.n_paths)
        self.paths = []
        for d in range(session.n_paths):
            t0 = time.time()
            self.paths.append(session.path(d, anchors[d]))
            p = self.paths[-1]
            print(
                f"  path {d + 1}: {int(p.present.sum())} trials, "
                f"{p.idx.size} imaged pixels, {time.time() - t0:.1f} s",
                flush=True,
            )
        self.had_file = self.file.exists()
        self.state = read_state(self.file, session)
        self.saved = ""
        self._lock = threading.Lock()

    def meta(self) -> dict:
        """What the page needs once: the session, its paths' statistics
        and the current state."""
        s = self.session
        paths = []
        for d, p in enumerate(self.paths):
            origins = np.unique(
                (p.frame_offset - p.frame_offset[p.anchor])[p.present],
                axis=0,
            )
            paths.append(
                {
                    "path": d + 1,
                    "rows": p.shape[0],
                    "cols": p.shape[1],
                    "channels": p.n_channels,
                    "anchor": p.anchor + 1,
                    "anchor_fn": p.stems[p.anchor],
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
                }
            )
        return {
            "label": self.label,
            "table": str(s.table_path),
            "file": str(self.file),
            "had_file": self.had_file,
            "saved": self.saved,
            "n_trials": s.n_trials,
            "start_min": _round(s.start_min, 3),
            "reasons": list(REASONS),
            "motion_sd_flag": MOTION_SD_FLAG,
            "paths": paths,
            "state": self.state,
        }

    def image(self, d: int, kind: str, q: dict) -> np.ndarray:
        """An image of zero-based path ``d`` at its imaged pixels.

        Parameters
        ----------
        d : int
            Zero-based path.
        kind : {'session', 'range', 'trial'}
            The mean over good trials not marked bad on this path; the
            mean over the present, unmarked trials ``first``..``last``;
            or trial ``trial``'s mean image.
        q : dict
            The request's other parameters (one-based trials).

        Returns
        -------
        ndarray of float32, (channels, pixels)
            Values at the path's imaged pixels (:meth:`pixels`).
        """
        p = self.paths[d]
        n = p.n_trials
        if kind == "trial":
            t = int(q["trial"]) - 1
            if not 0 <= t < n:
                raise ValueError(f"no trial {t + 1}")
            return p.vals[t].T
        marked = excluded_trials(self.state, len(self.paths), n)[d]
        if kind == "session":
            return p.mean_values(p.good & ~marked).T
        if kind == "range":
            first = max(1, int(q.get("first", 1)))
            last = min(n, int(q.get("last", n)))
            sel = np.zeros(n, bool)
            sel[first - 1 : last] = True
            return p.mean_values(sel & p.present & ~marked).T
        raise ValueError(f"unknown image kind {kind!r}")

    def coverage(self, d: int) -> np.ndarray:
        """How many of the session image's trials imaged each pixel of
        zero-based path ``d``: uint8 per imaged pixel, 255 = every good
        trial not marked bad on this path. SILo seeds sources only where
        every valid trial was imaged."""
        p = self.paths[d]
        marked = excluded_trials(self.state, len(self.paths), p.n_trials)[d]
        sel = p.good & ~marked
        sel = sel if sel.any() else p.present
        frac = np.isfinite(p.vals[sel]).all(2).mean(0)
        return np.floor(frac * 255).astype(np.uint8)

    def pixels(self, d: int) -> np.ndarray:
        """Flat canvas indices (row-major) of zero-based path ``d``'s
        imaged pixels, the pixels :meth:`image` gives values for."""
        return self.paths[d].idx.astype(np.uint32)

    def soma(self, d: int) -> dict:
        """Each trial's brightness inside the path's soma ROIs, relative
        to its median over good trials: ``{"ch1": [...], "ch2": [...]}``
        (empty without a soma)."""
        p = self.paths[d]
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

    def set_state(self, obj) -> dict:
        """Take the page's state, write the file and answer what changed.

        Parameters
        ----------
        obj : dict
            The state in canvas coordinates.

        Returns
        -------
        dict
            ``state`` (cleaned), ``saved`` (time) and ``soma`` per path.
        """
        s = self.session
        state = clean_state(obj, s.n_paths, s.n_trials)
        with self._lock:
            write_annotations(self.file, s, state)
            self.state = state
            self.saved = time.strftime("%H:%M:%S")
        return {
            "state": state,
            "saved": self.saved,
            "file": str(self.file),
            "soma": [self.soma(d) for d in range(s.n_paths)],
        }

    def traces(self, d: int, t: int) -> dict:
        """Trial ``t``'s motion and online offsets on path ``d`` (both
        zero-based), rounded."""
        out = self.session.trial_traces(d, t)
        return {
            k: (_round(v, 3) if isinstance(v, np.ndarray) else v)
            for k, v in out.items()
        }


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
        self, store=None, root=None, max_shift=15, workers=8, cache=True
    ):
        """Keep the session and the settings for the next ones."""
        self.store: Optional[AnnotatorStore] = store
        self.root = Path(root).expanduser() if root else None
        self.max_shift, self.workers, self.cache = max_shift, workers, cache
        self._lock = threading.Lock()

    def start_dir(self) -> str:
        """The folder the Open dialog shows first."""
        if self.store is not None:
            return str(self.store.session.table_path.parent.parent)
        return str((self.root or Path.cwd()).resolve())

    def meta(self) -> dict:
        """The open session's :meth:`AnnotatorStore.meta`, or
        ``{"empty": True}``; with the dialog's start folder."""
        store = self.store
        out = {"empty": True} if store is None else store.meta()
        out["browse"] = self.start_dir()
        return out

    def need(self) -> AnnotatorStore:
        """The open session.

        Raises
        ------
        ValueError
            If no session is open.
        """
        if self.store is None:
            raise ValueError("no session is open")
        return self.store

    def open(self, table) -> dict:
        """Open another session (the one before is dropped; everything it
        changed is already in its file) and answer its meta.

        Parameters
        ----------
        table : str or Path
            ``trial_table.h5`` or its folder.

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
            except (OSError, KeyError) as e:
                raise ValueError(f"{path}: {e}") from e
        return self.meta()

    def close(self) -> dict:
        """Drop the open session (its file is up to date)."""
        with self._lock:
            self.store = None
        return self.meta()


class _Handler(_BaseHandler):
    """Answers the annotator page (see the module docstring). Requests are
    checked as ``giant spine view``'s: a trusted ``Host`` only, and writes
    only as JSON from this server's own page."""

    hub: Hub

    def do_GET(self):
        """Route a GET request."""
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}

        def go():
            """Answer it."""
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
                img = self.hub.need().image(
                    int(q["path"]) - 1, q.get("kind", "session"), q
                )
                body = np.ascontiguousarray(img, np.float32).tobytes()
                shape = ",".join(str(n) for n in img.shape)
                self._send(
                    200, body, "application/octet-stream", {"X-Shape": shape}
                )
            elif u.path == "/api/coverage":
                cov = self.hub.need().coverage(int(q["path"]) - 1)
                self._send(200, cov.tobytes(), "application/octet-stream")
            elif u.path == "/api/pixels":
                idx = self.hub.need().pixels(int(q["path"]) - 1)
                self._send(200, idx.tobytes(), "application/octet-stream")
            elif u.path == "/api/traces":
                self._json(
                    self.hub.need().traces(
                        int(q["path"]) - 1, int(q["trial"]) - 1
                    )
                )
            else:
                raise LookupError(u.path)

        self._guard(go)

    def do_POST(self):
        """Save the page's state, or open or close a session."""
        u = urlparse(self.path)

        def go():
            """Answer it."""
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
            if u.path == "/api/open":
                self._json(self.hub.open(body.get("table")))
            elif u.path == "/api/close":
                self._json(self.hub.close())
            else:
                self._json(self.hub.need().set_state(body.get("state")))

        self._guard(go)


def make_server(hub, host="127.0.0.1", port=DEFAULT_PORT):
    """An HTTP server (not started), trusting the loopback names and
    ``host`` (every name when bound to all interfaces).

    Parameters
    ----------
    hub : Hub or AnnotatorStore or None
        The sessions to serve: a hub, one session, or none yet.
    host : str
    port : int
    """
    if not isinstance(hub, Hub):
        hub = Hub(hub)
    handler = type("Handler", (_Handler,), {"hub": hub})
    cls = _Server6 if ":" in host else ThreadingHTTPServer
    srv = cls((host.strip("[]"), port), handler)
    handler.allowed = allowed_hosts(host, srv.server_address[1])
    return srv


def add_arguments(p) -> None:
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
        help="do not keep the aligned mean images in "
        "<savedr>/annotations/cache",
    )
    p.add_argument("--label", default="", help="session label on the page")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument(
        "--no-browser", action="store_true", help="do not open a browser tab"
    )


def make_hub(args) -> Hub:
    """The hub for parsed ``giant annotate-raster`` arguments: with the
    named session open, or empty."""
    store = None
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
    return Hub(
        store, args.root, args.max_shift, args.workers, not args.no_cache
    )


def serve(args) -> int:
    """Run ``giant annotate-raster`` until interrupted."""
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

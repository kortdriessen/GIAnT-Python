"""``giant silo-view``: one completed SILo run in the browser.

``giant silo-view [RUN]`` serves http://127.0.0.1:8792. The page shows one
imaging path at a time: the mean image or the F0 image of either channel,
the combined activity image the seeds were found in, every seed with what
became of it (a saved source, removed by the kinetics test, removed by the
evidence test, never extracted) and the saved sources' footprints. Under
the image is a trace panel for the chosen source or ROI: least-squares and
denoised dF of either channel, with F0, the fitted events and the fit's
residual noise laid over them, and limits set by dragging.

A bar under the image goes through the trials: each trial's own mean, F0
and activity image in the session's frame, its mean image as registered
(before the trial-to-trial alignment) and the mean of each half of the
trial, with the alignment's numbers per trial (correlation with the
template, shift, discarded frames, motion) as a strip to pick trials from.

The page's movie mode shows every path side by side: the mean or F0 image
with the fitted activity played over it (each saved source's footprint
times its ``dF_denoised``, on the consensus canvas, at SILo's frame rate),
one trial at a time and the paths in step.

Without ``RUN`` the page starts with its "Open completed SILo run" dialog,
which lists the folders of this machine (the server's, when it runs
elsewhere); the same dialog switches runs without restarting. Only the
run's summaries are read (see :mod:`~giant_python.silo_viewer.run`), and
nothing is written.

API (GET unless noted; used by the page): ``/api/meta``,
``/api/browse?dir=``, ``/api/open`` (POST, JSON ``{"dir": ...}``),
``/api/image?path=&kind=`` (float32 rows x cols, ``X-Shape`` header; with
``&trial=&stage=`` one zero-based trial's image, see
:meth:`~giant_python.silo_viewer.run.SiloRun.trial_image`; ``X-Finite``:
its pixels with a value),
``/api/sources?path=`` (JSON), ``/api/footprints?path=`` (int32 ``ptr``,
int32 ``pix``, float32 ``w``, one after the other; ``X-Shape``: sources,
footprint pixels), ``/api/source?path=&id=`` (JSON),
``/api/trace?path=&id=&kind=&channel=`` and
``/api/roi_trace?path=&id=&kind=&channel=`` (float32 over the frames),
``/api/frames?path=`` (uint8 over the frames: 1 where discarded),
``/api/trials?path=`` (JSON: the frames of each trial and what the run
knows of its alignment, see
:meth:`~giant_python.silo_viewer.run.SiloRun.trials`),
``/api/activity?path=&trial=&channel=`` (float32 frames x sources:
``dF_denoised`` of every saved source in one zero-based trial, for the
movie; ``X-Shape`` header).
"""

from __future__ import annotations

import json
import os
import threading
import webbrowser
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import numpy as np

from ..spine.view.server import _bracket
from ..spine.view.server import _Handler as _BaseHandler
from ..spine.view.server import _Server6, allowed_hosts
from .run import SiloRun, is_run

PAGE = Path(__file__).with_name("page.html")
DEFAULT_PORT = 8792


def browse(directory) -> dict:
    """What the page's Open dialog lists for a folder.

    Parameters
    ----------
    directory : str or Path
        The folder (``~`` is expanded; a file gives its folder).

    Returns
    -------
    dict
        ``dir``, ``parent`` (None at the root), ``is_run`` (the folder
        itself holds a run's summaries) and ``dirs``: the subfolders as
        ``name`` and ``is_run`` (hidden folders are left out).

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
    dirs = []
    for e in entries:
        try:
            if e.is_dir() and not e.name.startswith("."):
                dirs.append({"name": e.name, "is_run": is_run(e.path)})
        except OSError:
            continue
    return {
        "dir": str(d),
        "parent": None if d.parent == d else str(d.parent),
        "is_run": is_run(d),
        "dirs": dirs,
    }


class Hub:
    """The run being served; the page's Open dialog replaces it.

    Parameters
    ----------
    run : SiloRun or None
        The run to start with (None: the page asks).
    root : str or Path, optional
        Folder the Open dialog starts in (default: the open run's parent,
        else the working directory).
    """

    def __init__(self, run: Optional[SiloRun] = None, root=None):
        """Keep the run and where the Open dialog starts."""
        self.run = run
        self.root = None if root is None else str(Path(root).expanduser())
        self.session_id = uuid4().hex
        self._lock = threading.RLock()

    def start_dir(self) -> str:
        """Where the Open dialog starts."""
        if self.root:
            return self.root
        if self.run is not None:
            return str(self.run.run_dir.parent)
        return os.getcwd()

    def meta(self) -> dict:
        """The open run's description (``run`` None without one)."""
        run = self.run
        return {
            "session_id": self.session_id,
            "start_dir": self.start_dir(),
            "run": None if run is None else run.describe(),
        }

    def need(self) -> SiloRun:
        """The open run.

        Raises
        ------
        ValueError
            If no run is open.
        """
        run = self.run
        if run is None:
            raise ValueError("no run is open")
        return run

    def open(self, folder) -> dict:
        """Open another run (the one before is dropped) and answer the
        meta.

        Raises
        ------
        ValueError
            If the folder holds no readable raster SILo summary.
        """
        path = Path(str(folder or "")).expanduser()
        if not path.is_dir():
            raise ValueError(f"no folder at {path}")
        try:
            run = SiloRun(path)
        except (OSError, KeyError) as e:
            raise ValueError(f"{path}: {e}") from e
        with self._lock:
            self.run = run
            self.session_id = uuid4().hex
        return self.meta()


def _binary(a, dtype) -> bytes:
    """An array's bytes, little-endian ``dtype``."""
    return np.ascontiguousarray(a, np.dtype(dtype).newbyteorder("<")).tobytes()


class _Handler(_BaseHandler):
    """Answers the page (see the module docstring). Requests are checked
    as ``giant spine view``'s: a trusted ``Host`` only, and the one POST
    only as JSON from this server's own page."""

    hub: Hub

    def do_GET(self):  # noqa: C901
        """Route a GET request."""
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        octet = "application/octet-stream"

        def go():
            """Answer it."""
            if self._untrusted_host():
                self._json({"error": "untrusted Host"}, 403)
                return
            hub = self.hub
            if u.path in ("/", "/index.html"):
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif u.path == "/api/meta":
                self._json(hub.meta())
            elif u.path == "/api/browse":
                self._json(browse(q.get("dir") or hub.start_dir()))
            elif u.path == "/api/image":
                run, kind = hub.need(), q.get("kind", "act")
                if "trial" in q:
                    img = run.trial_image(
                        int(q["path"]),
                        int(q["trial"]),
                        kind,
                        q.get("stage", "aligned"),
                    )
                else:
                    img = run.image(int(q["path"]), kind)
                head = {
                    "X-Shape": ",".join(str(n) for n in img.shape),
                    "X-Finite": str(int(np.isfinite(img).sum())),
                }
                self._send(200, _binary(img, np.float32), octet, head)
            elif u.path == "/api/sources":
                self._json(hub.need().sources(int(q["path"])))
            elif u.path == "/api/footprints":
                ptr, pix, w, _ = hub.need().footprints(int(q["path"]))
                body = (
                    _binary(ptr, np.int32)
                    + _binary(pix, np.int32)
                    + _binary(w, np.float32)
                )
                self._send(
                    200, body, octet, {"X-Shape": f"{ptr.size - 1},{pix.size}"}
                )
            elif u.path == "/api/source":
                self._json(hub.need().source(int(q["path"]), int(q["id"])))
            elif u.path in ("/api/trace", "/api/roi_trace"):
                run = hub.need()
                read = run.trace if u.path == "/api/trace" else run.roi_trace
                a = read(
                    int(q["path"]),
                    q["kind"],
                    int(q["id"]),
                    int(q.get("channel", run.activity_channel)),
                )
                self._send(200, _binary(a, np.float32), octet)
            elif u.path == "/api/activity":
                a = hub.need().trial_activity(
                    int(q["path"]),
                    int(q["trial"]),
                    int(q["channel"]) if "channel" in q else None,
                )
                shape = ",".join(str(n) for n in a.shape)
                self._send(
                    200, _binary(a, np.float32), octet, {"X-Shape": shape}
                )
            elif u.path == "/api/trials":
                self._json(hub.need().trials(int(q["path"])))
            elif u.path == "/api/frames":
                p = hub.need().path(int(q["path"]))
                self._send(200, _binary(p.discard, np.uint8), octet)
            else:
                raise LookupError(u.path)

        self._guard(go)

    def do_POST(self):
        """Open a run (JSON from this server's own page)."""
        u = urlparse(self.path)

        def go():
            """Answer it."""
            if self._untrusted_host():
                self._json({"error": "untrusted Host"}, 403)
                return
            if u.path != "/api/open":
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
            self._json(self.hub.open(body.get("dir")))

        self._guard(go)


def make_server(hub, host="127.0.0.1", port=DEFAULT_PORT):
    """An HTTP server (not started), trusting the loopback names and
    ``host`` (every name when bound to all interfaces).

    Parameters
    ----------
    hub : Hub or SiloRun or None
        The run to serve: a hub, one run, or none yet.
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
    """``giant silo-view``'s options."""
    p.add_argument(
        "run",
        nargs="?",
        default=None,
        help="folder of a completed SILo run (with experiment_summary.h5, "
        "directly or in source_extraction/); without it the page asks "
        "which run to open",
    )
    p.add_argument(
        "--root",
        default=None,
        help="folder the page's Open dialog starts in (default: the open "
        "run's parent, else the working directory)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument(
        "--no-browser", action="store_true", help="do not open a browser tab"
    )


def make_hub(args) -> Hub:
    """The hub for parsed ``giant silo-view`` arguments.

    Raises
    ------
    SystemExit
        If ``run`` is given and is not a readable run.
    """
    hub = Hub(None, getattr(args, "root", None))
    if getattr(args, "run", None):
        try:
            hub.open(args.run)
        except (ValueError, FileNotFoundError) as e:
            raise SystemExit(f"giant silo-view: {e}") from e
    return hub


def serve(args) -> int:
    """Run ``giant silo-view`` until interrupted."""
    hub = make_hub(args)
    server = make_server(hub, args.host, args.port)
    url = f"http://{_bracket(args.host)}:{server.server_address[1]}/"
    what = (
        "no run yet: choose one on the page"
        if hub.run is None
        else str(hub.run.run_dir)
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

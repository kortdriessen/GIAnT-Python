"""Tests of the raster annotator.

The session's canvas and statistics, the annotation file, and the server.
"""

import json
import shutil
import subprocess
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPMessage
from pathlib import Path

import h5py
import numpy as np
import pytest

from giant_python.annotator import files
from giant_python.annotator.server import (
    PAGE,
    AnnotatorStore,
    browse,
    make_hub,
    make_server,
    session_label,
)
from giant_python.annotator.session import (
    AnnotatorSession,
    _Matcher,
    shift_image,
)
from giant_python.annotator.state import (
    clean_state,
    mask_outline,
    polygon_mask,
)
from giant_python.cli import build_parser
from giant_python.extraction.raster.annotations import read_annotations

from . import synthetic as syn

SHIFTS = [(0, 0), (2, -3), (-1, 4), (3, 1), (0, -2), (-2, 0)]


@pytest.fixture
def session(tmp_path: Path) -> AnnotatorSession:
    """Six trials of one scene, moved by :data:`SHIFTS`, on two paths.

    Returns
    -------
    AnnotatorSession
        The annotator session opened on that trial table.
    """
    table = syn.make_session(tmp_path, [{"shift": s} for s in SHIFTS], n_paths=2)
    return AnnotatorSession.open(table)


def test_matcher_finds_a_shift() -> None:
    """The matcher returns the shift that maps an image onto the template."""
    base = syn.scene()[:60, :80].astype(np.float32)
    base[:, :10] = np.nan
    moved = shift_image(base, -3, 5)
    assert _Matcher(base, 10).shift(moved) == (3, -5)


def test_trials_are_aligned_on_the_canvas(session: AnnotatorSession) -> None:
    """Moved trials land on the same canvas pixels, relative to the anchor."""
    p = session.path(0)
    assert p.present.all() and not p.failed.any()
    rel = p.frame_offset - p.frame_offset[p.anchor]
    want = np.array(SHIFTS) - np.array(SHIFTS[p.anchor])
    assert np.array_equal(rel, want)
    spread = np.nanstd(p.vals[:, p.core, 0], axis=0)
    assert np.nanmax(spread) < 1e-4
    assert np.all(p.stats["match"] > 0.999)
    assert p.good.all()


def test_canvas_and_trial_coordinates_invert(session: AnnotatorSession) -> None:
    """A canvas point maps to a trial's frame and back."""
    p = session.path(0)
    xy = np.array([[12.5, 30.25], [40.0, 7.0]])
    for t in (0, 3):
        back = p.trial_to_canvas(p.canvas_to_trial(xy, t), t)
        assert np.allclose(back, xy)
    img = p.trial_image(p.anchor)
    off = p.frame_offset[p.anchor]
    mean = syn.frame(syn.scene(), shift=SHIFTS[p.anchor])
    r, c = 20, 25
    assert img[0, r, c] == mean[r + off[0], c + off[1], 0]


def test_frame_origins_place_the_trials(tmp_path: Path) -> None:
    """Trials with another frame origin and size show the same scene at the same canvas pixels."""
    trials = [{}, {}, {"origin": (0, 12), "shape": (60, 68)}, {}]
    p = AnnotatorSession.open(syn.make_session(tmp_path, trials)).path(0)
    assert p.frame_shape[2].tolist() == [60, 68]
    a = p.trial_image(0)[0]
    b = p.trial_image(2)[0]
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 1000
    assert np.allclose(a[both], b[both], atol=1e-4)
    assert p.stats["match"][2] > 0.999


def test_statistics_flag_dim_blurred_and_failed_trials(tmp_path: Path) -> None:
    """A dim trial is dim, a blurred one less sharp and a worse match.

    The table's flag and missing files are kept.
    """
    trials = [{}, {}, {"gain": 0.5}, {"blur": 3.0}, {}, None, {}, {}]
    table = syn.make_session(tmp_path, trials, failed=[4])
    p = AnnotatorSession.open(table).path(0)
    s = p.stats
    assert s["bright_ch1"][2] == pytest.approx(0.5, abs=0.02)
    assert s["bright_ch2"][0] == pytest.approx(1.0, abs=0.02)
    assert s["sharp"][3] < 0.6 < s["sharp"][0]
    assert s["match"][3] < s["match"][0]
    assert p.failed.tolist() == [0, 0, 0, 0, 1, 0, 0, 0]
    assert p.present.tolist() == [1, 1, 1, 1, 1, 0, 1, 1]
    assert np.isnan(s["match"][5]) and np.isnan(p.vals[5]).all()
    assert not p.good[4] and not p.good[5]
    assert s["n_frames"][0] == 160 and s["z_med"][0] == 0.5
    mean = p.mean_image()
    assert mean.shape == (2,) + p.shape and np.isfinite(mean).any()


def test_chunks_follow_the_raw_files(session: AnnotatorSession) -> None:
    """Consecutive trials of one raw file form an acquisition."""
    assert session.chunks(0) == [(0, 2), (3, 5)]
    assert session.start_min[1] == pytest.approx(1 / 3, abs=1e-3)


def test_cache_is_reused_until_a_file_changes(tmp_path: Path) -> None:
    """A second session reads the cache; a changed alignment file rebuilds."""
    table = syn.make_session(tmp_path, [{"shift": s} for s in SHIFTS])
    first = AnnotatorSession.open(table).path(0)
    cache = tmp_path / "annotations" / "cache" / "path1.npz"
    assert cache.exists()
    stamp = cache.stat().st_mtime_ns
    again = AnnotatorSession.open(table).path(0)
    assert cache.stat().st_mtime_ns == stamp
    assert np.array_equal(again.vals, first.vals, equal_nan=True)
    assert again.anchor == first.anchor
    for k, v in first.stats.items():
        assert np.array_equal(again.stats[k], v, equal_nan=True)
    moco = tmp_path / "motion_correction"
    syn.write_alignment(moco / "E1T1DMD1_ALIGNMENTDATA.h5", syn.frame(syn.scene(), gain=2.0))
    changed = AnnotatorSession.open(table).path(0)
    assert cache.stat().st_mtime_ns != stamp
    assert changed.stats["bright_ch1"][0] > 1.5


def test_clean_state_fits_labels_and_drops_what_is_invalid() -> None:
    """Labels fit their kind and are unique over the whole session.

    Bad ROIs go, and so do the exclusion zones and trial marks that earlier
    versions kept.
    """
    tri = [[1, 1], [9, 1], [5, 8]]
    raw = {
        "paths": [
            {
                "rois": [
                    {"kind": "soma", "label": "", "points": tri},
                    {"kind": "soma", "label": "cell A", "points": tri},
                    {"kind": "roi", "label": "my soma", "points": tri},
                    {"kind": "roi", "label": "SOMA1", "points": tri},
                    {"kind": "exclude", "label": "", "points": tri},
                    {"kind": "roi", "label": "x", "points": [[1, 1]]},
                ]
            },
            {
                "rois": [
                    {"kind": "soma", "label": "", "points": tri},
                    {"kind": "soma", "label": "soma1", "points": tri},
                    {"kind": "exclude", "label": "", "points": tri},
                    {"kind": "roi", "label": "My Soma", "points": tri},
                    {"kind": "roi", "label": "dend", "points": tri},
                    {"kind": "roi", "label": "dend", "points": tri},
                ]
            },
        ],
        "trials": {
            "2": {"paths": [1, 2, 7], "reasons": ["dim"], "note": "n"},
            "9": {"paths": [1]},
            "x": {"paths": [1]},
            "3": {"paths": []},
        },
    }
    out = clean_state(raw, 2)
    got = [(r["kind"], r["label"]) for r in out["paths"][0]["rois"]]
    assert got == [
        ("soma", "soma1"),
        ("soma", "soma cell A"),
        ("soma", "my soma"),
        ("soma", "soma2"),
    ]
    got = [(r["kind"], r["label"]) for r in out["paths"][1]["rois"]]
    assert got == [
        ("soma", "soma3"),
        ("soma", "soma4"),
        ("soma", "My Soma 2"),
        ("roi", "dend"),
        ("roi", "dend 2"),
    ]
    labels = [r["label"].lower() for p in out["paths"] for r in p["rois"]]
    assert len(set(labels)) == len(labels)
    assert set(out) == {"version", "paths"}
    with pytest.raises(ValueError):
        clean_state({"paths": [{"rois": [{"kind": "zzz"}]}]}, 1)


def test_polygon_mask_and_outline() -> None:
    """A polygon covers the pixels whose centres it contains.

    A mask's outline gives the mask back.
    """
    mask = polygon_mask([[2, 3], [6, 3], [6, 8], [2, 8]], (12, 10))
    want = np.zeros((12, 10), bool)
    want[3:8, 2:6] = True
    assert np.array_equal(mask, want)
    assert np.array_equal(polygon_mask(mask_outline(want), want.shape), want)
    assert mask_outline(np.zeros((4, 4), bool)) is None


STATE = {
    "paths": [
        {
            "rois": [
                {
                    "kind": "soma",
                    "label": "",
                    "points": [[20, 15], [32, 15], [32, 27], [20, 27]],
                },
                {
                    "kind": "roi",
                    "label": "dendrite",
                    "points": [[10, 40], [18, 40], [18, 45], [10, 45]],
                },
            ]
        },
        {"rois": []},
    ],
}


def test_the_file_is_what_silo_reads(session: AnnotatorSession, tmp_path: Path) -> None:
    """Somata and ROIs are written as SILo's reader expects, in the anchor trial's frame."""
    out = files.write_annotations(tmp_path / "a" / "annotations.h5", session, STATE)
    p = session.path(0)
    off = p.frame_offset[p.anchor]
    entries = read_annotations(out)
    assert [e.path for e in entries] == [1, 2]
    assert entries[0].fn == p.stems[p.anchor]
    assert files.anchor_stems(out, 2)[1] == session.path(1).stems[session.path(1).anchor]
    assert [(r.label, r.is_soma) for r in entries[0].rois] == [
        ("soma1", True),
        ("dendrite", False),
    ]
    soma = entries[0].rois[0]
    want = np.zeros(tuple(p.frame_shape[p.anchor]), bool)
    want[15 + off[0] : 27 + off[0], 20 + off[1] : 32 + off[1]] = True
    assert soma.type == "polygon" and np.array_equal(soma.mask, want)
    # images.roi [x, y], one-based pixel centres
    assert np.allclose(soma.position[0], [20 + off[1] + 0.5, 15 + off[0] + 0.5])
    with h5py.File(out, "r") as f:
        assert f["schema_version"][()].item() == 2
        assert f["coords_zero_indexed"][()].item() == 1
        assert f["Path1/n_rois"].dtype == np.uint32
        assert f["Path1/roi_001/mask"].shape == want.T.shape
        assert f["Path1/roi_001/label"].dtype == np.uint16


def test_the_state_comes_back_and_survives_a_new_canvas(
    session: AnnotatorSession, tmp_path: Path
) -> None:
    """A saved state is restored exactly, also on a canvas with another origin.

    The polygons are stored in the anchor trial's frame.
    """
    out = files.write_annotations(tmp_path / "annotations.h5", session, STATE)
    want = clean_state(STATE, 2)
    assert files.read_state(out, session) == want
    assert files.anchor_stems(out, 2)[0] == session.path(0).stems[session.path(0).anchor]
    other = AnnotatorSession.open(session.table_path, cache=False)
    anchors = files.anchor_stems(out, 2)
    p = other.path(0, anchors[0])
    p.frame_offset += [3, -2]  # as if the canvas were cropped elsewhere
    other.path(1, anchors[1])
    moved = files.read_state(out, other)
    a = np.array(want["paths"][0]["rois"][0]["points"])
    b = np.array(moved["paths"][0]["rois"][0]["points"])
    assert np.allclose(b - a, [2, -3])


def test_a_matlab_file_is_imported_and_kept(session: AnnotatorSession, tmp_path: Path) -> None:
    """ROIs of a file the annotator did not write are read as polygons in canvas coordinates.

    The file is copied aside before it is replaced.
    """
    out = tmp_path / "annotations.h5"
    p = session.path(0)
    drawn = 2  # the trial the MATLAB annotation was drawn on
    pts = np.array([[30.0, 20.0], [44.0, 20.0], [44.0, 33.0], [30.0, 33.0]])
    with h5py.File(out, "w") as f:
        f["coords_zero_indexed"] = np.array([[1]], np.uint8)
        g = f.create_group("Path1")
        g["fn"] = files._chars(p.stems[drawn])
        g["n_rois"] = np.array([[2]], np.uint32)
        files._write_roi(g.create_group("roi_001"), "soma1", pts, p.frame_shape[drawn])
        circle = g.create_group("roi_002")
        circle["type"] = files._chars("images.roi.Circle")
        circle["label"] = files._chars("ring")
        mask = np.zeros(tuple(p.frame_shape[drawn]), np.uint8)
        mask[40:50, 50:62] = 1
        circle["mask"] = mask.T
    fresh = AnnotatorSession.open(session.table_path, cache=False)
    assert files.anchor_stems(out, 2) == [p.stems[drawn], ""]
    data = fresh.path(0, p.stems[drawn])
    fresh.path(1)
    assert data.anchor == drawn
    state = files.read_state(out, fresh)
    rois = state["paths"][0]["rois"]
    assert [(r["kind"], r["label"]) for r in rois] == [
        ("soma", "soma1"),
        ("roi", "ring"),
    ]
    assert np.allclose(rois[0]["points"], data.trial_to_canvas(pts, drawn))
    ring = polygon_mask(data.canvas_to_trial(rois[1]["points"], drawn), mask.shape)
    assert np.array_equal(ring, mask.astype(bool))
    before = out.read_bytes()
    files.write_annotations(out, fresh, state)
    backup = tmp_path / "annotations.h5.before-annotator"
    assert backup.read_bytes() == before
    files.write_annotations(out, fresh, state)
    assert len(list(tmp_path.glob("annotations.h5.before-annotator*"))) == 1
    again = read_annotations(out)[0]
    assert again.fn == p.stems[drawn]
    assert np.array_equal(again.rois[0].mask, polygon_mask(pts, mask.shape))


def _get(url: str) -> dict | tuple[bytes, HTTPMessage]:
    """Fetch a GET's JSON body, or its bytes and headers.

    Returns
    -------
    dict or tuple[bytes, HTTPMessage]
        The decoded JSON body if the response is JSON; else the body bytes
        and the response headers.
    """
    with urllib.request.urlopen(url, timeout=30) as r:
        body = r.read()
        if r.headers["Content-Type"] == "application/json":
            return json.loads(body)
        return body, r.headers


def _post(
    url: str, obj: dict, ctype: str = "application/json", origin: str | None = None
) -> tuple[int, dict]:
    """Send a POST and return its status and JSON body.

    Returns
    -------
    tuple[int, dict]
        The HTTP status code and the decoded JSON body (also for an HTTP
        error status).
    """
    headers = {"Content-Type": ctype}
    if origin:
        headers["Origin"] = origin
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_serves_the_page_and_saves(session: AnnotatorSession) -> None:
    """The server answers the page's requests and writes the file on a POST of the state.

    Other origins and content types are refused.
    """
    store = AnnotatorStore(session)
    srv = make_server(store, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        page, headers = _get(base + "/")
        assert b"Raster annotator" in page
        meta = _get(base + "/api/meta")
        assert meta["n_trials"] == 6 and len(meta["paths"]) == 2
        p0 = meta["paths"][0]
        assert len(p0["stats"]["match"]) == 6 and p0["chunks"] == [
            [1, 3],
            [4, 6],
        ]
        assert meta["state"]["paths"] == [{"rois": []}, {"rois": []}]
        assert not meta["had_file"]
        body, _ = _get(base + "/api/pixels?path=1")
        idx = np.frombuffer(body, np.uint32)
        assert np.array_equal(idx, session.path(0).idx)
        for query in (
            "kind=session",
            "kind=trial&trial=2",
            "kind=range&first=2&last=3",
        ):
            body, headers = _get(base + f"/api/image?path=1&{query}")
            shape = [int(v) for v in headers["X-Shape"].split(",")]
            assert shape == [2, idx.size]
            assert len(body) == 4 * np.prod(shape)
        vals = np.frombuffer(body, np.float32).reshape(shape)
        with np.errstate(all="ignore"):
            want = np.nanmean(session.path(0).vals[1:3], axis=0).T
        assert np.allclose(vals, want, equal_nan=True, atol=1e-5)
        traces = _get(base + "/api/traces?path=1&trial=1")
        assert len(traces["motion_r"]) == 160
        code, saved = _post(
            base + "/api/state",
            {
                "state": STATE,
                "session_id": meta["session_id"],
                "state_revision": meta["state_revision"],
            },
        )
        assert code == 200 and store.file.exists()
        assert saved["state"]["paths"][0]["rois"][0]["label"] == "soma1"
        cov = np.frombuffer(_get(base + "/api/coverage?path=1")[0], np.uint8)
        assert cov.size == idx.size and cov.max() == 255 and cov.min() < 255
        assert len(saved["soma"][0]["ch1"]) == 6 and saved["soma"][1] == {}
        assert saved["soma"][0]["ch1"][0] == pytest.approx(1.0, abs=0.05)
        assert len(read_annotations(store.file)[0].rois) == 2
        assert _get(base + "/api/meta")["state"] == saved["state"]
        assert _post(base + "/api/state", {}, ctype="text/plain")[0] == 415
        code, _ = _post(base + "/api/state", {}, origin="http://evil.example")
        assert code == 403
        assert _post(base + "/api/nothing", {})[0] == 404
        with pytest.raises(urllib.error.HTTPError):
            _get(base + "/api/image?path=1&kind=trial&trial=99")
    finally:
        srv.shutdown()
        srv.server_close()
    again = AnnotatorStore(AnnotatorSession.open(session.table_path))
    assert again.had_file and again.state == store.state


def test_browse_lists_folders_and_tables(session: AnnotatorSession, tmp_path: Path) -> None:
    """The Open dialog's listing names subfolders and trial tables.

    It finds tables below a folder and says which sessions have annotations.
    """
    files.write_annotations(tmp_path / "annotations" / "annotations.h5", session, STATE)
    other = tmp_path / "sub" / "deep"
    syn.make_session(other, [{}, {}])
    here = browse(tmp_path)
    assert here["dir"] == str(tmp_path.resolve())
    assert "sub" in here["dirs"] and here["parent"] == str(tmp_path.parent)
    assert [(t["name"], t["annotated"]) for t in here["tables"]] == [("trial_table.h5", True)]
    assert "found" not in here
    found = browse(tmp_path, find=True)["found"]
    assert [(t["name"], t["annotated"]) for t in found] == [
        ("trial_table.h5", True),
        ("sub/deep/trial_table.h5", False),
    ]
    assert browse(tmp_path / "trial_table.h5")["dir"] == here["dir"]
    with pytest.raises(ValueError):
        browse(tmp_path / "nothing here")
    assert session_label(other / "trial_table.h5") == "sub/deep"


def test_server_opens_and_switches_sessions(tmp_path: Path) -> None:
    """Started without a session, the server lists folders.

    It opens the session the page names, switches to another and closes it.
    """
    first = syn.make_session(tmp_path / "a" / "out", [{}, {}, {}])
    second = syn.make_session(tmp_path / "b" / "out", [{}, {}])
    srv = make_server(None, port=0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        meta = _get(base + "/api/meta")
        assert meta["empty"] and "browse" in meta
        with pytest.raises(urllib.error.HTTPError):
            _get(base + "/api/pixels?path=1")
        listing = _get(base + f"/api/browse?dir={tmp_path}&find=1")
        assert [t["name"] for t in listing["found"]] == [
            "a/out/trial_table.h5",
            "b/out/trial_table.h5",
        ]
        code, meta = _post(
            base + "/api/open",
            {"table": str(first), "session_id": meta["session_id"]},
        )
        assert code == 200 and meta["n_trials"] == 3
        assert meta["label"] == "a/out" and meta["browse"] == str(first.parent.parent)
        assert (
            _post(
                base + "/api/state",
                {
                    "state": STATE,
                    "session_id": meta["session_id"],
                    "state_revision": meta["state_revision"],
                },
            )[0]
            == 200
        )
        code, meta = _post(
            base + "/api/open",
            {"table": str(second.parent), "session_id": meta["session_id"]},
        )
        assert code == 200 and meta["n_trials"] == 2
        assert _get(base + "/api/meta")["state"]["paths"][0]["rois"] == []
        code, err = _post(
            base + "/api/open",
            {
                "table": str(tmp_path / "x.h5"),
                "session_id": meta["session_id"],
            },
        )
        assert code == 400 and "no trial table" in err["error"]
        assert _get(base + "/api/meta")["n_trials"] == 2
        code, meta = _post(base + "/api/close", {"session_id": meta["session_id"]})
        assert code == 200 and meta["empty"]
        code, meta = _post(
            base + "/api/open",
            {"table": str(first), "session_id": meta["session_id"]},
        )
        assert len(meta["state"]["paths"][0]["rois"]) == 2
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_has_the_command() -> None:
    """``giant annotate-raster`` parses its table and options."""
    args = build_parser().parse_args(["annotate-raster", "t.h5", "--port", "0", "--no-browser"])
    assert args.command == "annotate-raster"
    assert args.trial_table == "t.h5" and args.no_browser
    assert args.max_shift == 15 and args.annotations is None
    bare = build_parser().parse_args(["annotate-raster", "--root", "/data"])
    assert bare.trial_table is None and bare.root == "/data"


@contextmanager
def _serve(store: AnnotatorStore) -> Iterator[str]:
    """Run a loopback annotator server for the duration of a test.

    Yields
    ------
    str
        The base URL of the server.
    """
    srv = make_server(store, port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_stale_tab_cannot_write_after_a_switch(tmp_path: Path) -> None:
    """Switching one tab invalidates the other tab's save, Open and Close."""
    a = syn.make_session(tmp_path / "a", [{}, {}])
    b = syn.make_session(tmp_path / "b", [{}, {}])
    with _serve(AnnotatorStore(AnnotatorSession.open(a))) as base:
        tab_a = _get(base + "/api/meta")
        tab_b = _get(base + "/api/meta")
        assert tab_a["session_id"] == tab_b["session_id"]
        code, tab_b = _post(
            base + "/api/open",
            {"table": str(b), "session_id": tab_b["session_id"]},
        )
        assert code == 200 and tab_b["session_id"] != tab_a["session_id"]
        assert (
            _post(
                base + "/api/state",
                {
                    "state": STATE,
                    "session_id": tab_b["session_id"],
                    "state_revision": tab_b["state_revision"],
                },
            )[0]
            == 200
        )
        path = b.parent / "annotations" / "annotations.h5"
        before = path.read_bytes()
        for route, body in (
            ("state", {"state": {"paths": []}}),
            ("close", {}),
            ("open", {"table": str(a)}),
        ):
            code, reply = _post(
                base + f"/api/{route}",
                dict(body, session_id=tab_a["session_id"]),
            )
            assert code == 409 and "Reload" in reply["error"]
        assert _post(base + "/api/state", {"state": STATE})[0] == 409
        assert _get(base + "/api/meta")["table"] == str(b)
        assert path.read_bytes() == before


def test_stale_tab_cannot_overwrite_a_save_in_the_same_session(session: AnnotatorSession) -> None:
    """A second tab's old snapshot cannot erase an ROI the first tab added."""
    store = AnnotatorStore(session)
    store.set_state({"paths": [{"rois": STATE["paths"][0]["rois"][:1]}]})
    with _serve(store) as base:
        tab_a = _get(base + "/api/meta")
        tab_b = _get(base + "/api/meta")
        assert tab_a["session_id"] == tab_b["session_id"]
        assert tab_a["state_revision"] == tab_b["state_revision"]
        code, saved = _post(
            base + "/api/state",
            {
                "state": STATE,
                "session_id": tab_a["session_id"],
                "state_revision": tab_a["state_revision"],
            },
        )
        assert code == 200
        assert saved["state_revision"] == tab_a["state_revision"] + 1
        assert len(saved["state"]["paths"][0]["rois"]) == 2
        before = store.file.read_bytes()
        tab_b["state"]["paths"][0]["rois"][0]["label"] = "soma renamed"
        code, reply = _post(
            base + "/api/state",
            {
                "state": tab_b["state"],
                "session_id": tab_b["session_id"],
                "state_revision": tab_b["state_revision"],
            },
        )
        assert code == 409
        assert reply["state_revision"] == saved["state_revision"]
        assert "Another tab changed this session" in reply["error"]
        assert "Reload" in reply["error"]
        latest = _get(base + "/api/meta")
        assert latest["state_revision"] == saved["state_revision"]
        assert latest["state"] == saved["state"]
        assert store.file.read_bytes() == before


def test_wider_trial_roi_cannot_silently_clip(tmp_path: Path) -> None:
    """A visible ROI outside the anchor is rejected and SILo keeps its mask."""
    table = syn.make_session(tmp_path, [{"shape": (60, 48)}, {}])
    session = AnnotatorSession.open(table, cache=False)
    p = session.path(0, session.stem(0, 0))
    store = AnnotatorStore(session)
    inside = [[24, 20], [30, 20], [30, 26], [24, 26]]
    outside = [[52, 20], [58, 20], [58, 26], [52, 26]]
    roi = {"kind": "soma", "label": "soma1"}
    pts = p.trial_to_canvas(inside, 0).tolist()
    store.set_state({"paths": [{"rois": [dict(roi, points=pts)]}]})
    before = store.file.read_bytes()
    pts = p.trial_to_canvas(outside, 1)
    visible = polygon_mask(pts, p.shape) & np.isfinite(p.trial_image(1)[0])
    assert visible.sum() == 36
    with pytest.raises(ValueError, match="crosses the anchor frame"):
        store.set_state({"paths": [{"rois": [dict(roi, points=pts.tolist())]}]})
    assert store.meta()["paths"][0]["edit_bounds"][2:] == [48, 60]
    entry = read_annotations(store.file)[0]
    assert entry.fn == p.stems[0] and store.file.read_bytes() == before
    assert np.array_equal(entry.rois[0].mask, polygon_mask(inside, p.frame_shape[0]))


def test_edit_preserves_an_untouched_matlab_mask(session: AnnotatorSession, tmp_path: Path) -> None:
    """Editing a different ROI keeps the imported soma's hole and island."""
    p = session.path(0)
    out = tmp_path / "annotations.h5"
    mask = np.zeros(syn.FRAME, bool)
    mask[16:32, 18:34] = True
    mask[20:28, 22:31] = False
    mask[39:44, 50:56] = True
    with h5py.File(out, "w") as f:
        g = f.create_group("Path1")
        g["fn"] = files._chars(p.stems[p.anchor])
        g["n_rois"] = [[2]]
        for i, m in enumerate([mask, np.roll(mask, 8, axis=1)], 1):
            r = g.create_group(f"roi_{i:03d}")
            r["label"] = files._chars(f"soma{i}")
            r["mask"] = m.T
    state = files.read_state(out, session)
    rois = state["paths"][0]["rois"]
    rois[1]["points"][0][0] += 1
    rois.reverse()
    files.write_annotations(out, session, state)
    changed, original = read_annotations(out)[0].rois
    assert changed.label == "soma2" and original.label == "soma1"
    assert np.array_equal(
        changed.mask,
        polygon_mask(p.canvas_to_trial(rois[0]["points"], p.anchor), mask.shape),
    )
    assert np.array_equal(original.mask, mask)
    state = files.read_state(out, session)
    state["paths"][0]["rois"][1]["label"] = "soma original"
    files.write_annotations(out, session, state)
    original = read_annotations(out)[0].rois[1]
    assert original.label == "soma original"
    assert np.array_equal(original.mask, mask)


def test_shifted_edges_survive_and_legacy_points_stay_in_the_trial(tmp_path: Path) -> None:
    """A shifted trial retains all pixels and old points keep their frame."""
    table = syn.make_session(tmp_path, [{}, {}, {}])
    session = AnnotatorSession.open(table, cache=False, max_shift=5)
    img = np.random.default_rng(3).random((30, 40, 2), dtype=np.float32)
    moved = np.roll(img, 3, axis=1)
    for i, mean in enumerate([img, img, moved]):
        syn.write_alignment(session.alignment(0, i), mean)
    p = session.path(0, session.stem(0, 0))
    assert (p.frame_offset[2] - p.frame_offset[0]).tolist() == [0, 3]
    r, c = -p.frame_offset[2]
    actual = p.trial_image(2)
    assert np.isfinite(actual[0]).sum() == 1200
    assert np.array_equal(actual[:, r : r + 30, c : c + 40], np.moveaxis(moved, -1, 0))

    path = tmp_path / "legacy.h5"
    pts = [[5, 4], [10, 4], [10, 9], [5, 9]]
    stem = p.stems[0]
    old_state = {
        "paths": [
            {
                "anchor_fn": stem,
                "rois": [{"kind": "roi", "label": "roi1", "points": pts}],
            }
        ]
    }
    with h5py.File(path, "w") as f:
        f["Path1/fn"] = files._chars(stem)
        f["annotator/state_json"] = json.dumps(old_state)
    got = files.read_state(path, session)["paths"][0]["rois"][0]
    assert np.array_equal(p.canvas_to_trial(got["points"], 0), pts)


def test_unavailable_path_is_disabled_and_its_annotations_survive(tmp_path: Path) -> None:
    """A usable path can save while an unavailable MATLAB path is copied."""
    table = syn.make_session(tmp_path, [{}, {}], n_paths=2)
    session = AnnotatorSession.open(table, cache=False)
    path = tmp_path / "annotations.h5"
    mask = np.zeros(syn.FRAME, bool)
    mask[12:15, 20:25] = True
    stem = session.stem(0, 0)
    with h5py.File(path, "w") as f:
        f["DMD1/fn"] = files._chars(stem)
        f["DMD1/n_rois"] = [[1]]
        f["DMD1/roi_001/label"] = files._chars("soma1")
        f["DMD1/roi_001/mask"] = mask.T
        f["DMD1/roi_001/position"] = [[21.0, 26.0, 26.0], [13.0, 13.0, 16.0]]
        f["DMD1/alignment_ncc"] = [[0.8]]
    before = read_annotations(path)[0]
    for i in range(session.n_trials):
        session.alignment(0, i).unlink()
    store = AnnotatorStore(session, path)
    assert store.meta()["paths"][0]["unavailable"]
    with pytest.raises(ValueError, match="no readable alignment file"):
        store.image(0, "session", {})
    assert np.isfinite(store.image(1, "session", {})).any()
    assert store.meta()["reserved_labels"] == ["soma1"]
    saved = store.set_state({"paths": [{"rois": []}, STATE["paths"][0]]})
    a, b = read_annotations(path)
    assert a.fn == before.fn and len(b.rois) == 2
    assert [r.label for r in a.rois] == ["soma1"]
    assert b.rois[0].label == saved["state"]["paths"][1]["rois"][0]["label"]
    assert b.rois[0].label == "soma2"
    assert np.array_equal(a.rois[0].mask, before.rois[0].mask)
    assert np.array_equal(a.rois[0].position, before.rois[0].position)
    with h5py.File(path) as f:
        assert f["Path1/alignment_ncc"][()].item() == 0.8


def test_empty_trial_range_returns_no_other_trials(tmp_path: Path) -> None:
    """An empty selected range returns NaNs while the session still loads."""
    table = syn.make_session(tmp_path, [{}, None, {}], failed=[0, 2])
    store = AnnotatorStore(AnnotatorSession.open(table))
    with _serve(store) as base:
        url = base + "/api/image?path=1&"
        body, _ = _get(url + "kind=range&first=2&last=2")
        assert np.isnan(np.frombuffer(body, np.float32)).all()
        body, _ = _get(url + "kind=session")
        assert np.isfinite(np.frombuffer(body, np.float32)).any()


def test_matlab_completion_is_separate_from_the_editor_anchor(session: AnnotatorSession) -> None:
    """An editor anchor leaves an untouched path unannotated in MATLAB."""
    store = AnnotatorStore(session)
    store.set_state(STATE)
    a, b = read_annotations(store.file)
    assert a.fn and not b.fn
    assert files.anchor_stems(store.file, 2)[1]
    store.set_state({"paths": [{"rois": []}, {"rois": []}]})
    a, b = read_annotations(store.file)
    assert a.fn and not a.rois and not b.fn


def test_cli_overrides_require_a_table() -> None:
    """File overrides fail at launch instead of being ignored by the picker."""
    parser = build_parser()
    for flag in ("--annotations", "--moco-dir"):
        args = parser.parse_args(["annotate-raster", flag, "scratch"])
        with pytest.raises(ValueError, match="require a trial table"):
            make_hub(args)


def _run_page_script(code: str) -> None:
    """Run the shipped page's functions in Node with minimal DOM stubs."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed for this page regression")
    script = PAGE.read_text().split("<script>", 1)[1].split("</script>", 1)[0]
    assert script.rstrip().endswith("start();")
    subprocess.run(
        [node, "--unhandled-rejections=strict", "-"],
        input="'use strict';\n"
        + "globalThis.document = {createElement: () => ({})};\n"
        + script.rstrip().removesuffix("start();")
        + code,
        text=True,
        check=True,
        timeout=10,
    )


def test_autosave_serializes_edits_and_blocks_switch_on_failure() -> None:
    """A delayed save cannot relabel a survivor or let a failed edit switch."""
    _run_page_script("""
const assert = require('node:assert/strict');
const status = {textContent: ''};
document.getElementById = () => status;
setTimeout = () => 1;
clearTimeout = () => {};
renderRois = renderTrial = paint = drawTimeline = () => {};
setStatus = (s) => { status.textContent = s; };
let pickerError, requests = [];
pickMsg = (s, err) => { if (err) pickerError = s; };
getJSON = (url, opts) => new Promise((resolve, reject) => {
  requests.push({url, body: JSON.parse(opts.body), resolve, reject});
});
(async () => {
  M = {session_id: 'session-a', state_revision: 0, paths: [{}]};
  state = {paths: [{rois: [{label: 'A'}, {label: 'B'}]}]};
  changed();
  const first = save();
  state.paths[0].rois.shift();
  changed();
  assert.equal(save(), first);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].body.state_revision, 0);
  requests[0].resolve({soma: [{}], state: requests[0].body.state,
    state_revision: 1});
  await first;
  assert.equal(state.paths[0].rois[0].label, 'B');
  const opening = openTable('other-table');
  assert.equal(requests[1].body.session_id, 'session-a');
  assert.equal(requests[1].body.state_revision, 1);
  assert.equal(requests[1].body.state.paths[0].rois[0].label, 'B');
  requests[1].reject(new Error('disk full'));
  await opening;
  assert.deepEqual(requests.map(r => r.url), ['/api/state', '/api/state']);
  assert.match(pickerError, /disk full/);
})();
""")


def test_autosave_repaints_an_roi_reclassified_as_soma() -> None:
    """The list and overlay use the kind the server saved for a renamed ROI."""
    _run_page_script("""
const assert = require('node:assert/strict');
setTimeout = () => 1;
clearTimeout = () => {};
setStatus = renderTrial = drawTimeline = () => {};
let listedKind, paintedKind;
renderRois = () => { listedKind = rois()[0].kind; };
paint = () => { paintedKind = rois()[0].kind; };
getJSON = async () => ({soma: [{}], state_revision: 1,
  state: {paths: [{rois: [{label: 'near soma 2', kind: 'soma'}]}]}});
(async () => {
  M = {session_id: 'session-a', state_revision: 0, paths: [{}]};
  state = {paths: [{rois: [{label: 'near soma', kind: 'roi'}]}]};
  changed();
  assert.equal(await save(), true);
  assert.equal(rois()[0].label, 'near soma 2');
  assert.equal(listedKind, 'soma');
  assert.equal(paintedKind, 'soma');
})();
""")


def test_prefetched_trial_repaints_when_it_becomes_visible() -> None:
    """A pending background request repaints when its trial is selected."""
    _run_page_script("""
const assert = require('node:assert/strict');
let repaints = 0;
paint = () => { repaints++; };
globalThis.fetch = async () => ({
  ok: true, headers: {get: () => '1,1'},
  arrayBuffer: async () => new Float32Array([5]).buffer,
});
(async () => {
  S.view = 'trial';
  getImage('trial', 3, true);
  await images.get(imageKey('trial', 3));
  assert.equal(repaints, 0);
  getImage('trial', 2, true);
  S.t = 2;
  assert.equal(getImage('trial'), null);
  await images.get(imageKey('trial'));
  assert.equal(getImage('trial').data[0], 5);
  assert.equal(repaints, 1);
})();
""")


def test_readme_scope_points_raster_roi_users_to_annotate_raster() -> None:
    """The README scope points raster ROI users to the Python command."""
    readme = (PAGE.parents[3] / "README.md").read_text()
    scope = next(line for line in readme.splitlines() if "**Scope.**" in line)
    assert "`giant annotate-raster` to draw soma and plain ROIs" in scope

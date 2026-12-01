"""Tests of the raster annotator: the session's canvas and statistics,
the annotation file, and the server."""

import json
import threading
import urllib.error
import urllib.request

import h5py
import numpy as np
import pytest

from giant_python.annotator import files
from giant_python.annotator.server import (
    AnnotatorStore,
    browse,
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
    excluded_trials,
    mask_outline,
    polygon_mask,
)
from giant_python.cli import build_parser
from giant_python.extraction.raster.annotations import read_annotations

from . import synthetic as syn

SHIFTS = [(0, 0), (2, -3), (-1, 4), (3, 1), (0, -2), (-2, 0)]


@pytest.fixture
def session(tmp_path):
    """Six trials of one scene, moved by :data:`SHIFTS`, on two paths."""
    table = syn.make_session(
        tmp_path, [{"shift": s} for s in SHIFTS], n_paths=2
    )
    return AnnotatorSession.open(table)


def test_matcher_finds_a_shift():
    """The matcher returns the shift that maps an image onto the template."""
    base = syn.scene()[:60, :80].astype(np.float32)
    base[:, :10] = np.nan
    moved = shift_image(base, -3, 5)
    assert _Matcher(base, 10).shift(moved) == (3, -5)


def test_trials_are_aligned_on_the_canvas(session):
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


def test_canvas_and_trial_coordinates_invert(session):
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


def test_frame_origins_place_the_trials(tmp_path):
    """Trials with another frame origin and size show the same scene at the
    same canvas pixels."""
    trials = [{}, {}, {"origin": (0, 12), "shape": (60, 68)}, {}]
    p = AnnotatorSession.open(syn.make_session(tmp_path, trials)).path(0)
    assert p.frame_shape[2].tolist() == [60, 68]
    a = p.trial_image(0)[0]
    b = p.trial_image(2)[0]
    both = np.isfinite(a) & np.isfinite(b)
    assert both.sum() > 1000
    assert np.allclose(a[both], b[both], atol=1e-4)
    assert p.stats["match"][2] > 0.999


def test_statistics_flag_dim_blurred_and_failed_trials(tmp_path):
    """A dim trial is dim, a blurred one less sharp and a worse match, and
    the table's flag and missing files are kept."""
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


def test_chunks_follow_the_raw_files(session):
    """Consecutive trials of one raw file form an acquisition."""
    assert session.chunks(0) == [(0, 2), (3, 5)]
    assert session.start_min[1] == pytest.approx(1 / 3, abs=1e-3)


def test_cache_is_reused_until_a_file_changes(tmp_path):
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
    syn.write_alignment(
        moco / "E1T1DMD1_ALIGNMENTDATA.h5", syn.frame(syn.scene(), gain=2.0)
    )
    changed = AnnotatorSession.open(table).path(0)
    assert cache.stat().st_mtime_ns != stamp
    assert changed.stats["bright_ch1"][0] > 1.5


def test_clean_state_fits_labels_and_drops_what_is_invalid():
    """Labels fit their kind and are unique over the whole session; bad
    ROIs and marks go."""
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
    out = clean_state(raw, 2, 4)
    got = [(r["kind"], r["label"]) for r in out["paths"][0]["rois"]]
    assert got == [
        ("soma", "soma1"),
        ("soma", "soma cell A"),
        ("soma", "my soma"),
        ("soma", "soma2"),
        ("exclude", "exclude1"),
    ]
    got = [(r["kind"], r["label"]) for r in out["paths"][1]["rois"]]
    assert got == [
        ("soma", "soma3"),
        ("soma", "soma4"),
        ("exclude", "exclude2"),
        ("soma", "My Soma 2"),
        ("roi", "dend"),
        ("roi", "dend 2"),
    ]
    labels = [r["label"].lower() for p in out["paths"] for r in p["rois"]]
    assert len(set(labels)) == len(labels)
    assert out["trials"] == {
        "2": {"paths": [1, 2], "reasons": ["dim"], "note": "n"}
    }
    assert excluded_trials(out, 2, 4).tolist() == [[0, 1, 0, 0]] * 2
    with pytest.raises(ValueError):
        clean_state({"paths": [{"rois": [{"kind": "zzz"}]}]}, 1, 1)


def test_polygon_mask_and_outline():
    """A polygon covers the pixels whose centres it contains, and a mask's
    outline gives the mask back."""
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
                    "kind": "exclude",
                    "label": "vessel",
                    "points": [[40, 30], [52, 30], [46, 41]],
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
    "trials": {"3": {"paths": [1, 2], "reasons": ["dim"], "note": "a"}},
}


def test_the_file_is_what_silo_reads(session, tmp_path):
    """Somata and ROIs are written as SILo's reader expects, in the anchor
    trial's frame; zones and marks go to the annotator's group."""
    out = files.write_annotations(
        tmp_path / "a" / "annotations.h5", session, STATE
    )
    p = session.path(0)
    off = p.frame_offset[p.anchor]
    entries = read_annotations(out)
    assert [e.path for e in entries] == [1, 2]
    assert entries[0].fn == p.stems[p.anchor]
    assert entries[1].fn == session.path(1).stems[session.path(1).anchor]
    assert [(r.label, r.is_soma) for r in entries[0].rois] == [
        ("soma1", True),
        ("dendrite", False),
    ]
    soma = entries[0].rois[0]
    want = np.zeros(tuple(p.frame_shape[p.anchor]), bool)
    want[15 + off[0] : 27 + off[0], 20 + off[1] : 32 + off[1]] = True
    assert soma.type == "polygon" and np.array_equal(soma.mask, want)
    # images.roi [x, y], one-based pixel centres
    assert np.allclose(
        soma.position[0], [20 + off[1] + 0.5, 15 + off[0] + 0.5]
    )
    excluded, masks = files.read_exclusions(out, 2, 6)
    assert excluded[:, 2].all() and excluded.sum() == 2
    assert masks[1] is None and masks[0].shape == want.shape
    zone = polygon_mask(
        p.canvas_to_trial([[40, 30], [52, 30], [46, 41]], p.anchor),
        want.shape,
    )
    assert np.array_equal(masks[0], zone)
    with h5py.File(out, "r") as f:
        assert f["schema_version"][()].item() == 2
        assert f["coords_zero_indexed"][()].item() == 1
        assert f["Path1/n_rois"].dtype == np.uint32
        assert f["Path1/roi_001/mask"].shape == want.T.shape
        assert f["Path1/roi_001/label"].dtype == np.uint16


def test_the_state_comes_back_and_survives_a_new_canvas(session, tmp_path):
    """A saved state is restored exactly, also on a canvas with another
    origin (the polygons are stored in the anchor trial's frame)."""
    out = files.write_annotations(tmp_path / "annotations.h5", session, STATE)
    want = clean_state(STATE, 2, 6)
    assert files.read_state(out, session) == want
    assert (
        files.anchor_stems(out, 2)[0]
        == session.path(0).stems[session.path(0).anchor]
    )
    other = AnnotatorSession.open(session.table_path, cache=False)
    anchors = files.anchor_stems(out, 2)
    p = other.path(0, anchors[0])
    p.frame_offset += [3, -2]  # as if the canvas were cropped elsewhere
    other.path(1, anchors[1])
    moved = files.read_state(out, other)
    a = np.array(want["paths"][0]["rois"][0]["points"])
    b = np.array(moved["paths"][0]["rois"][0]["points"])
    assert np.allclose(b - a, [2, -3])
    assert moved["trials"] == want["trials"]


def test_a_matlab_file_is_imported_and_kept(session, tmp_path):
    """ROIs of a file the annotator did not write are read as polygons in
    canvas coordinates, and the file is copied aside before it is replaced."""
    out = tmp_path / "annotations.h5"
    p = session.path(0)
    drawn = 2  # the trial the MATLAB annotation was drawn on
    pts = np.array([[30.0, 20.0], [44.0, 20.0], [44.0, 33.0], [30.0, 33.0]])
    with h5py.File(out, "w") as f:
        f["coords_zero_indexed"] = np.array([[1]], np.uint8)
        g = f.create_group("Path1")
        g["fn"] = files._chars(p.stems[drawn])
        g["n_rois"] = np.array([[2]], np.uint32)
        files._write_roi(
            g.create_group("roi_001"), "soma1", pts, p.frame_shape[drawn]
        )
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
    ring = polygon_mask(
        data.canvas_to_trial(rois[1]["points"], drawn), mask.shape
    )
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


def _get(url):
    """A GET's JSON body, or its bytes and headers."""
    with urllib.request.urlopen(url, timeout=30) as r:
        body = r.read()
        if r.headers["Content-Type"] == "application/json":
            return json.loads(body)
        return body, r.headers


def _post(url, obj, ctype="application/json", origin=None):
    """A POST's status and JSON body."""
    headers = {"Content-Type": ctype}
    if origin:
        headers["Origin"] = origin
    req = urllib.request.Request(
        url, data=json.dumps(obj).encode(), headers=headers
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_server_serves_the_page_and_saves(session):
    """The server answers the page's requests and writes the file on a
    POST of the state; other origins and content types are refused."""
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
        code, saved = _post(base + "/api/state", {"state": STATE})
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


def test_browse_lists_folders_and_tables(session, tmp_path):
    """The Open dialog's listing names subfolders and trial tables, finds
    tables below a folder and says which sessions have annotations."""
    files.write_annotations(
        tmp_path / "annotations" / "annotations.h5", session, STATE
    )
    other = tmp_path / "sub" / "deep"
    syn.make_session(other, [{}, {}])
    here = browse(tmp_path)
    assert here["dir"] == str(tmp_path.resolve())
    assert "sub" in here["dirs"] and here["parent"] == str(tmp_path.parent)
    assert [(t["name"], t["annotated"]) for t in here["tables"]] == [
        ("trial_table.h5", True)
    ]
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


def test_server_opens_and_switches_sessions(tmp_path):
    """Started without a session, the server lists folders, opens the
    session the page names, switches to another and closes it."""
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
        code, meta = _post(base + "/api/open", {"table": str(first)})
        assert code == 200 and meta["n_trials"] == 3
        assert meta["label"] == "a/out" and meta["browse"] == str(
            first.parent.parent
        )
        assert _post(base + "/api/state", {"state": STATE})[0] == 200
        code, meta = _post(base + "/api/open", {"table": str(second.parent)})
        assert code == 200 and meta["n_trials"] == 2
        assert _get(base + "/api/meta")["state"]["paths"][0]["rois"] == []
        code, err = _post(
            base + "/api/open", {"table": str(tmp_path / "x.h5")}
        )
        assert code == 400 and "no trial table" in err["error"]
        assert _get(base + "/api/meta")["n_trials"] == 2
        code, meta = _post(base + "/api/close", {})
        assert code == 200 and meta["empty"]
        code, meta = _post(base + "/api/open", {"table": str(first)})
        assert len(meta["state"]["paths"][0]["rois"]) == 3
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_has_the_command():
    """``giant annotate-raster`` parses its table and options."""
    args = build_parser().parse_args(
        ["annotate-raster", "t.h5", "--port", "0", "--no-browser"]
    )
    assert args.command == "annotate-raster"
    assert args.trial_table == "t.h5" and args.no_browser
    assert args.max_shift == 15 and args.annotations is None
    bare = build_parser().parse_args(["annotate-raster", "--root", "/data"])
    assert bare.trial_table is None and bare.root == "/data"

"""The run reader and the server of ``giant silo-view``."""

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from giant_python.cli import build_parser
from giant_python.silo_viewer.run import SiloRun, is_run, robust_z
from giant_python.silo_viewer.server import Hub, browse, make_hub, make_server

from .synthetic import (
    CENTRES,
    CORR,
    N_FRAMES,
    N_TRIALS,
    REJECTED,
    UNUSED,
    H,
    W,
    activity,
    footprint,
    mean_images,
    trace,
    write_run,
)

TOTAL = N_TRIALS * N_FRAMES


def test_robust_z():
    """Robust SDs above the median; no SD for a mostly constant image."""
    rng = np.random.default_rng(1)
    img = rng.normal(5.0, 2.0, size=(60, 60))
    img[0, 0] = np.nan
    z, unit = robust_z(img)
    assert unit == "sd" and z.dtype == np.float32
    assert abs(np.nanmedian(z)) < 1e-6
    assert 0.9 < np.nanstd(z) < 1.1
    flat = np.zeros((10, 10))
    flat[3, 3] = 4.0
    z, unit = robust_z(flat)
    assert unit == "raw" and z[3, 3] == 4.0 and z[0, 0] == 0.0


def test_run_reads_the_summary(tmp_path):
    """Images, seeds, footprints and traces come back as written."""
    folder = write_run(tmp_path)
    assert is_run(folder) and not is_run(tmp_path)
    run = SiloRun(folder)
    assert run.paths == [1]
    assert run.activity_channel == 2 and run.analyze_hz == 200.0
    d = run.describe()
    info = d["paths"][0]
    assert info["shape"] == [H, W] and info["channels"] == 2
    assert info["trials"] == N_TRIALS and info["frames"] == TOTAL
    assert info["has_f0"] and info["has_plan"] and info["rois"] == 1
    assert "F0_core" in info["traces"] and info["roi_traces"] == ["F", "Fsvd"]
    assert d["params"]["peakMethod"] == "wmf"

    assert run.image(1, "mean1").shape == (H, W)
    assert np.all(run.image(1, "mean1") == 7.0)
    np.testing.assert_allclose(
        run.image(1, "f02"), run.image(1, "mean2") / 2, equal_nan=True
    )
    act = run.image(1, "act")
    r, c = (int(v) for v in CENTRES[0])
    assert act[r, c] > 10 and np.isnan(act[0, 0])
    rois = run.image(1, "rois")
    assert rois[3, 25] == 1 and rois[10, 10] == 0
    with pytest.raises(ValueError):
        run.image(1, "mean3")
    with pytest.raises(ValueError):
        run.image(2, "act")

    s = run.sources(1)
    assert s["counts"] == {
        "kept": 3,
        "kinetics": 1,
        "evidence": 1,
        "unused": 1,
    }
    assert s["rois"] == ["soma1"] and s["act_unit"] == "sd"
    kept = [x for x in s["seeds"] if x["status"] == "kept"]
    assert [x["source"] for x in kept] == [0, 1, 2]
    # the plan's sub-pixel position replaces the seed's pixel
    assert (kept[0]["row"], kept[0]["col"]) == (5.2, 6.2)
    kin = next(x for x in s["seeds"] if x["status"] == "kinetics")
    assert kin["kinetic_score"] == 0.05 and kin["source"] is None
    assert (kin["row"], kin["col"]) == (2.9, 19.9)
    ev = next(x for x in s["seeds"] if x["status"] == "evidence")
    assert ev["event_rate"] == 0.5 and ev["snr"] == 0.4
    un = next(x for x in s["seeds"] if x["status"] == "unused")
    assert (un["row"], un["col"]) == tuple(UNUSED)
    assert s["sources"][1]["row"] == CENTRES[1, 0] + 0.25
    assert s["sources"][2]["snr"] == 3.0

    ptr, pix, w, width = run.footprints(1)
    assert ptr.tolist() == [0, 9, 18, 27]
    for i, centre in enumerate(CENTRES):
        img = np.zeros(H * W, np.float32)
        img[pix[ptr[i] : ptr[i + 1]]] = w[ptr[i] : ptr[i + 1]]
        np.testing.assert_allclose(img.reshape(H, W), footprint(centre))
    assert np.all(np.isfinite(width))

    for kind in ("dF_ls", "dF_denoised", "events", "F0", "F0_core"):
        for source in (0, 2):
            for channel in (1, 2):
                a = run.trace(1, kind, source, channel)
                assert a.dtype == np.float32 and a.shape == (TOTAL,)
                np.testing.assert_allclose(
                    a, trace(kind, source, channel - 1), rtol=1e-6
                )
    np.testing.assert_allclose(
        run.roi_trace(1, "Fsvd", 0, 1), trace("dF_ls", 7, 0) + 1, rtol=1e-6
    )
    for bad in (
        lambda: run.trace(1, "dF_ls", 3, 1),
        lambda: run.trace(1, "dF_ls", 0, 3),
        lambda: run.trace(1, "nope", 0, 1),
        lambda: run.trace(2, "dF_ls", 0, 1),
        lambda: run.roi_trace(1, "F", 1, 1),
    ):
        with pytest.raises(ValueError):
            bad()

    block = run.trial_activity(1, 1)  # the activity channel (2)
    assert block.dtype == np.float32 and block.shape == (N_FRAMES, 3)
    for source in range(3):
        np.testing.assert_allclose(
            block[:, source],
            trace("dF_denoised", source, 1)[N_FRAMES : 2 * N_FRAMES],
            rtol=1e-6,
        )
    np.testing.assert_allclose(
        run.trial_activity(1, 2, channel=1, kind="F0")[:, 2],
        trace("F0", 2, 0)[2 * N_FRAMES :],
        rtol=1e-6,
    )
    for bad in (
        lambda: run.trial_activity(1, N_TRIALS),
        lambda: run.trial_activity(1, 0, channel=3),
        lambda: run.trial_activity(1, 0, kind="nope"),
    ):
        with pytest.raises(ValueError):
            bad()

    one = run.source(1, 0)
    assert one["pixels"] == 9 and one["snr"] == 1.0
    assert one["trial_snr"] == [0.0, None, 2.0]
    assert run.path(1).discard[:6].tolist() == [True] * 5 + [False]


def test_trial_images_and_numbers(tmp_path):
    """Each trial's images at every stage, and what is known of it."""
    run = SiloRun(write_run(tmp_path, table=True))
    assert run.table == tmp_path.resolve() / "trial_table.h5"
    info = run.describe()["paths"][0]
    assert info["trial_stages"] == ["aligned", "registered", "half1", "half2"]
    assert info["trial_f0"] and info["trial_act"]
    mean, act = mean_images(), activity()

    # in the session's frame, from the per-trial summary
    for t in (0, 1):
        for c in (1, 2):
            a = run.trial_image(1, t, f"mean{c}")
            assert a.dtype == np.float32 and a.shape == (H, W)
            np.testing.assert_allclose(a, mean[c - 1] + t, equal_nan=True)
        np.testing.assert_allclose(
            run.trial_image(1, t, "f02"), (mean[1] + t) / 2, equal_nan=True
        )
        np.testing.assert_allclose(
            run.trial_image(1, t, "act"),
            robust_z(act + t)[0],
            atol=1e-4,
            equal_nan=True,
        )
    assert np.isnan(run.trial_image(1, 2, "mean1")).all()

    # before the trial-to-trial alignment, from the localization files
    np.testing.assert_array_equal(
        run.trial_image(1, 0, "mean1", "registered"), np.full((H, W), 100.0)
    )
    np.testing.assert_array_equal(
        run.trial_image(1, 0, "mean2", "half1"), np.full((H, W), 99.5)
    )
    np.testing.assert_array_equal(
        run.trial_image(1, 0, "mean2", "half2"), np.full((H, W), 101.5)
    )
    # the narrower image starts two columns later on the raster
    a = run.trial_image(1, 1, "mean1", "registered")
    assert np.isnan(a[:, :2]).all() and np.all(a[:, 2:] == 101.0)
    a = run.trial_image(1, 1, "act", "registered")
    np.testing.assert_allclose(
        a[:, 2:], robust_z(act[:, : W - 2] + 1)[0], atol=1e-4, equal_nan=True
    )
    # a trial SILo was not given: registration's own mean image
    np.testing.assert_array_equal(
        run.trial_image(1, 2, "mean2", "registered"), np.full((H, W), 9.0)
    )
    assert np.isnan(run.trial_image(1, 2, "mean2", "half1")).all()
    assert np.isnan(run.trial_image(1, 2, "act", "registered")).all()
    for bad in (
        lambda: run.trial_image(1, N_TRIALS, "mean1"),
        lambda: run.trial_image(1, 0, "mean3"),
        lambda: run.trial_image(1, 0, "nope"),
        lambda: run.trial_image(1, 0, "mean1", "nope"),
        lambda: run.trial_image(1, 0, "f01", "registered"),
        lambda: run.trial_image(1, 0, "act", "half1"),
        lambda: run.trial_image(2, 0, "mean1"),
    ):
        with pytest.raises(ValueError):
            bad()

    t = run.trials(1)
    assert json.loads(json.dumps(t)) == t
    assert t["n_frames"] == [N_FRAMES] * N_TRIALS
    assert t["has_plan"] and t["has_table"]
    assert t["given"] == [True, True, False]
    assert t["used"] == [True, False, False]
    assert t["corr"] == [CORR[0], CORR[1], None] and t["corr_thresh"] == 0.9
    # without the raster offset
    assert t["shift"] == [[0.5, -0.25], [1.0, -0.5], [None, None]]
    assert t["offset"] == [[0, 0], [0, 2], [0, 0]]
    assert t["covered"] == [0.5, 0.25, None] and t["template"] == [0]
    assert t["name"] == ["E1T1DMD1", "E1T2DMD1", "E1T3DMD1"]
    assert t["registration_failed"] == [False, False, True]
    assert t["discarded"] == [5 / N_FRAMES, 0.0, 0.0]
    np.testing.assert_allclose(t["motion"], [3.0, 3.0, 3.0])


def test_run_without_plan_or_per_trial(tmp_path):
    """Neither file is needed; what they add is left out."""
    run = SiloRun(write_run(tmp_path, plan=False, per_trial=False))
    info = run.describe()["paths"][0]
    assert info["trial_stages"] == [] and not info["trial_f0"]
    assert run.table is None and run.describe()["trial_table"] is None
    t = run.trials(1)
    assert not t["has_plan"] and not t["has_table"] and "corr" not in t
    assert t["n_frames"] == [N_FRAMES] * N_TRIALS and len(t["motion"]) == 3
    with pytest.raises(ValueError):
        run.trial_image(1, 0, "mean1")
    assert np.isnan(run.trial_image(1, 0, "mean1", "registered")).all()
    s = run.sources(1)
    assert s["counts"]["unused"] == 0 and not s["has_plan"]
    kept = [x for x in s["seeds"] if x["status"] == "kept"]
    assert (kept[0]["row"], kept[0]["col"]) == tuple(CENTRES[0])
    assert len(s["seeds"]) == 3 + REJECTED.shape[0]
    assert run.source(1, 1)["trial_snr"] is None
    assert not run.describe()["paths"][0]["has_plan"]


def test_browse_and_hub(tmp_path):
    """The Open dialog's listing and switching runs."""
    folder = write_run(tmp_path)
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "other").mkdir()
    b = browse(tmp_path)
    assert b["dir"] == str(tmp_path.resolve()) and not b["is_run"]
    assert b["dirs"] == [
        {"name": "other", "is_run": False},
        {"name": "run", "is_run": True},
    ]
    assert browse(folder)["is_run"]
    assert browse(folder / "experiment_summary.h5")["dir"] == str(folder)
    with pytest.raises(ValueError):
        browse(tmp_path / "missing")
    hub = Hub()
    assert hub.meta()["run"] is None
    with pytest.raises(ValueError):
        hub.need()
    first = hub.session_id
    meta = hub.open(folder)
    assert meta["run"]["name"] == "run" and hub.session_id != first
    assert hub.start_dir() == str(tmp_path.resolve())
    for bad in (tmp_path / "other", tmp_path / "missing"):
        with pytest.raises((ValueError, FileNotFoundError)):
            hub.open(bad)
    assert hub.need().run_dir == folder.resolve()


@pytest.fixture
def server(tmp_path):
    """A running server on the synthetic run."""
    folder = write_run(tmp_path)
    args = build_parser().parse_args(
        ["silo-view", str(folder), "--port", "0", "--no-browser"]
    )
    assert args.command == "silo-view"
    hub = make_hub(args)
    srv = make_server(hub, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", folder
    srv.shutdown()
    srv.server_close()


def _get(url):
    """Body and headers of a GET."""
    with urllib.request.urlopen(url, timeout=10) as r:
        return r.read(), dict(r.headers)


def _post(url, obj, ctype="application/json", origin=None):
    """Status and JSON of a POST."""
    req = urllib.request.Request(
        url, json.dumps(obj).encode(), {"Content-Type": ctype}
    )
    if origin:
        req.add_header("Origin", origin)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_api(server):
    """Every route the page uses."""
    url, folder = server
    body, _ = _get(url + "/")
    assert b"SILo Viewer" in body
    meta = json.loads(_get(url + "/api/meta")[0])
    assert meta["run"]["folder"] == str(folder.resolve())
    body, head = _get(url + "/api/image?path=1&kind=act")
    assert head["X-Shape"] == f"{H},{W}"
    assert np.frombuffer(body, "<f4").size == H * W
    s = json.loads(_get(url + "/api/sources?path=1")[0])
    assert s["counts"]["kept"] == 3
    body, head = _get(url + "/api/footprints?path=1")
    n, m = (int(v) for v in head["X-Shape"].split(","))
    assert (n, m) == (3, 27) and len(body) == 4 * (n + 1 + 2 * m)
    ptr = np.frombuffer(body, "<i4", n + 1)
    w = np.frombuffer(body, "<f4", m, 4 * (n + 1 + m))
    assert ptr[-1] == m and abs(w[:9].sum() - 1) < 1e-6
    one = json.loads(_get(url + "/api/source?path=1&id=2")[0])
    assert one["id"] == 2 and one["trial_snr"] == [6.0, 7.0, 8.0]
    q = "path=1&id=1&kind=F0&channel=2"
    a = np.frombuffer(_get(f"{url}/api/trace?{q}")[0], "<f4")
    np.testing.assert_allclose(a, trace("F0", 1, 1), rtol=1e-6)
    # without a channel: the activity channel (2)
    a = np.frombuffer(
        _get(f"{url}/api/trace?path=1&id=0&kind=dF_ls")[0], "<f4"
    )
    np.testing.assert_allclose(a, trace("dF_ls", 0, 1), rtol=1e-6)
    q = "path=1&id=0&kind=F&channel=1"
    a = np.frombuffer(_get(f"{url}/api/roi_trace?{q}")[0], "<f4")
    np.testing.assert_allclose(a, trace("dF_ls", 7, 0), rtol=1e-6)
    d = np.frombuffer(_get(url + "/api/frames?path=1")[0], np.uint8)
    assert d.size == TOTAL and d.sum() == 5
    t = json.loads(_get(url + "/api/trials?path=1")[0])
    assert t["n_frames"] == [N_FRAMES] * N_TRIALS
    assert t["used"] == [True, False, False] and not t["has_table"]
    body, head = _get(url + "/api/image?path=1&kind=mean1&trial=1")
    assert head["X-Shape"] == f"{H},{W}" and head["X-Finite"] == str(H * W)
    assert np.all(np.frombuffer(body, "<f4") == 8.0)
    q = "path=1&kind=mean2&trial=1&stage=half2"
    body, head = _get(f"{url}/api/image?{q}")
    assert head["X-Finite"] == str(H * (W - 2))
    assert np.nanmax(np.frombuffer(body, "<f4")) == 102.5
    # a trial SILo was not given, without the trial table: no image
    q = "path=1&kind=mean2&trial=2&stage=registered"
    assert _get(f"{url}/api/image?{q}")[1]["X-Finite"] == "0"
    body, head = _get(url + "/api/activity?path=1&trial=2")
    assert head["X-Shape"] == f"{N_FRAMES},3"
    block = np.frombuffer(body, "<f4").reshape(N_FRAMES, 3)
    np.testing.assert_allclose(
        block[:, 1], trace("dF_denoised", 1, 1)[2 * N_FRAMES :], rtol=1e-6
    )
    b = json.loads(_get(url + "/api/browse")[0])
    assert {"name": "run", "is_run": True} in b["dirs"]


def test_api_errors_and_open(server, tmp_path):
    """Errors are JSON; only this page's JSON may switch runs."""
    url, folder = server
    for path, code in (
        ("/api/image?path=1&kind=nope", 400),
        ("/api/image?path=9&kind=act", 400),
        ("/api/trace?path=1&id=99&kind=dF_ls", 400),
        ("/api/source?path=1&id=99", 400),
        ("/api/activity?path=1&trial=99", 400),
        ("/api/image?path=1&kind=mean1&trial=99", 400),
        ("/api/image?path=1&kind=mean1&trial=0&stage=nope", 400),
        ("/api/image?path=1&kind=f01&trial=0&stage=half1", 400),
        ("/api/trials?path=9", 400),
        ("/api/nothing", 404),
    ):
        with pytest.raises(urllib.error.HTTPError) as e:
            _get(url + path)
        assert e.value.code == code
        assert "error" in json.loads(e.value.read())
    req = urllib.request.Request(url + "/api/meta", headers={"Host": "evil"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 403
    code, _ = _post(
        url + "/api/open", {"dir": str(folder)}, ctype="text/plain"
    )
    assert code == 415
    code, _ = _post(
        url + "/api/open", {"dir": str(folder)}, origin="http://evil.example"
    )
    assert code == 403
    code, body = _post(url + "/api/open", {"dir": str(tmp_path / "missing")})
    assert code == 400 and "error" in body
    code, body = _post(url + "/api/open", {"dir": str(folder)})
    assert code == 200 and body["run"]["name"] == "run"


def test_cli_rejects_a_folder_without_a_run(tmp_path):
    """``giant silo-view FOLDER`` stops when the folder is not a run."""
    args = build_parser().parse_args(["silo-view", str(tmp_path)])
    with pytest.raises(SystemExit):
        make_hub(args)

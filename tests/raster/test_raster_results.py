"""Tests of results files: solved subproblems of a trial-path.

The results files are written by the solve stage and assembled by the collect stage.
"""

from pathlib import Path

import h5py
import numpy as np
import numpy.typing as npt
import pytest

from giant_python.extraction.raster.results import (
    TrialOutcome,
    TrialRecord,
    read_results,
    subproblem_results,
    trial_outcome,
    write_results,
)
from giant_python.extraction.raster.solver import (
    SubproblemResult,
    assemble_results,
    process_result,
)
from giant_python.extraction.raster.solver_setup import SolverParams

N_PX, N_SRC, N_T = 9, 4, 50


def record(seed: int = 0) -> TrialRecord:
    """Return a trial's record.

    Parameters
    ----------
    seed : int, default 0
        Seed of the random generator that fills the record.

    Returns
    -------
    TrialRecord
        A record of N_T frames of random traces, with a random discard mask.
    """
    rng = np.random.default_rng(seed)
    return TrialRecord(
        frame_lines=np.arange(1, N_T + 1) * 40,
        discard=rng.random(N_T) < 0.1,
        global_f=rng.random((2, N_T)),
        roi_f=rng.random((3, 2, N_T)),
        roi_fsvd=rng.random((3, 2, N_T)),
    )


def solved(seed: int = 1) -> dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]:
    """Return three subproblems' placements and results.

    Parameters
    ----------
    seed : int, default 1
        Seed of the random generator that fills the results.

    Returns
    -------
    dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]
        For each subproblem index, its pixels, its sources and its result.
    """
    rng = np.random.default_rng(seed)
    placements = [
        (np.array([0, 1, 2, 3]), np.array([0])),
        (np.array([3, 4, 5]), np.array([1, 2])),
        (np.array([6, 7, 8]), np.array([3])),
    ]
    out = {}
    for k, (pix, src) in enumerate(placements):
        n_s = src.size
        out[k] = (
            pix,
            src,
            SubproblemResult(
                footprints=rng.random((pix.size, n_s)),
                events=rng.random((2, n_s, N_T)),
                ls=rng.random((2, n_s, N_T)),
                f0=rng.random((2, n_s, N_T)),
                snr=rng.random(n_s),
                info={"activity1": {"iterations": k, "seconds": 0.1}},
            ),
        )
    return out


def attrs(**kw: object) -> dict[str, object]:
    """Return a results file's attributes.

    Parameters
    ----------
    **kw : object
        Attributes that replace or add to the defaults.

    Returns
    -------
    dict[str, object]
        The attributes of a consistent results file of the three subproblems of :func:`solved`,
        updated with kw.
    """
    a = {
        "settings_hash": "h",
        "container": "path1_trial0001.h5",
        "container_hash": "c",
        "path": 1,
        "trial": 1,
        "n_subproblems": 3,
        "n_pixels": N_PX,
        "n_sources": N_SRC,
        "photon_scale": 25.0,
        "extracted": 1,
    }
    a.update(kw)
    return a


def test_round_trip(tmp_path: Path) -> None:
    """The record, every result and the attributes come back."""
    rec, res = record(), solved()
    write_results(tmp_path / "r.h5", rec, res, attrs())
    back = read_results(tmp_path / "r.h5")
    for name in ("frame_lines", "discard", "global_f", "roi_f", "roi_fsvd"):
        np.testing.assert_array_equal(getattr(back.record, name), getattr(rec, name))
    assert sorted(back.results) == [0, 1, 2]
    for k, (pix, src, r) in res.items():
        bp, bs, br = back.results[k]
        np.testing.assert_array_equal(bp, pix)
        np.testing.assert_array_equal(bs, src)
        for name in ("footprints", "events", "ls", "f0", "snr"):
            np.testing.assert_array_equal(getattr(br, name), getattr(r, name))
        assert br.info == r.info
    assert back.attrs["container"] == "path1_trial0001.h5"
    assert back.attrs["n_subproblems"] == 3
    light = read_results(tmp_path / "r.h5", data=False)
    assert light.results == {0: None, 1: None, 2: None}
    assert not list(tmp_path.glob("*.partial"))


def test_assembly_does_not_depend_on_the_split(tmp_path: Path) -> None:
    """One file or one per subproblem: the same trial.

    The trial is equal to assembleResults and processResult of the results.
    """
    rec, res = record(), solved()
    p = SolverParams()
    write_results(tmp_path / "all.h5", rec, res, attrs())
    whole = trial_outcome([read_results(tmp_path / "all.h5")], p)
    parts = []
    for k in res:
        f = tmp_path / f"s{k}.h5"
        write_results(f, rec, {k: res[k]}, attrs())
        parts.append(read_results(f))
    split = trial_outcome(parts[::-1], p)

    class Place:
        """What assemble_results reads of a subproblem."""

        def __init__(self, pix: np.ndarray, src: np.ndarray) -> None:
            """Placement only."""
            self.pixels, self.sources = pix, src

    direct = process_result(
        assemble_results(
            [Place(pix, src) for pix, src, _ in res.values()],
            [r for _, _, r in res.values()],
            N_PX,
            N_SRC,
            25.0,
        ),
        p,
        rec.discard,
    )
    for got in (whole, split):
        for name in ("footprints", "events", "denoised", "ls", "f0", "snr"):
            np.testing.assert_array_equal(getattr(got.activity, name), getattr(direct, name))
        np.testing.assert_array_equal(got.record.global_f, rec.global_f)


def test_incomplete_or_conflicting_results_raise(tmp_path: Path) -> None:
    """A missing subproblem, two different results of one, and files of two containers are errors.

    All three are errors of the assembly.
    """
    rec, res = record(), solved()
    p = SolverParams()
    write_results(tmp_path / "a.h5", rec, {0: res[0], 1: res[1]}, attrs())
    with pytest.raises(ValueError, match="no results"):
        trial_outcome([read_results(tmp_path / "a.h5")], p)
    other = solved(seed=5)
    write_results(tmp_path / "b.h5", rec, {1: other[1], 2: res[2]}, attrs())
    with pytest.raises(ValueError, match="two different results"):
        trial_outcome(
            [read_results(tmp_path / "a.h5"), read_results(tmp_path / "b.h5")],
            p,
        )
    write_results(tmp_path / "c.h5", rec, {2: res[2]}, attrs(container_hash="other"))
    with pytest.raises(ValueError, match="different containers"):
        trial_outcome(
            [read_results(tmp_path / "a.h5"), read_results(tmp_path / "c.h5")],
            p,
        )
    with pytest.raises(ValueError):
        trial_outcome([], p)
    # the same results placed elsewhere
    moved = dict(res)
    moved[2] = (res[2][0] + 0, np.array([2]), res[2][2])
    write_results(tmp_path / "d.h5", rec, {2: res[2]}, attrs())
    write_results(tmp_path / "e.h5", rec, {2: moved[2]}, attrs())
    write_results(tmp_path / "f.h5", rec, {0: res[0], 1: res[1]}, attrs())
    with pytest.raises(ValueError, match="two different results"):
        trial_outcome([read_results(tmp_path / n) for n in ("f.h5", "d.h5", "e.h5")], p)
    # parts solved with different settings
    write_results(tmp_path / "g.h5", rec, {2: res[2]}, attrs(solve_settings="lam 0.5"))
    write_results(
        tmp_path / "h.h5",
        rec,
        {0: res[0], 1: res[1]},
        attrs(solve_settings="lam 0.9"),
    )
    with pytest.raises(ValueError, match="different settings"):
        trial_outcome([read_results(tmp_path / n) for n in ("g.h5", "h.h5")], p)


def test_trial_not_extracted(tmp_path: Path) -> None:
    """A trial too short to extract has its record and no sources."""
    rec = record()
    write_results(tmp_path / "s.h5", rec, {}, attrs(extracted=0))
    out = trial_outcome([read_results(tmp_path / "s.h5")], SolverParams())
    assert out.activity is None
    assert out.record.n_frames == N_T


def test_subproblem_results() -> None:
    """Placements of solved subproblems, with their container indices."""

    class Sub:
        """A subproblem's placement."""

        def __init__(self, k: int) -> None:
            """Pixels and sources of subproblem k."""
            self.pixels, self.sources = np.array([k]), np.array([k])

    res = subproblem_results([Sub(4), Sub(7)], ["a", "b"], [4, 7])
    assert sorted(res) == [4, 7] and res[7][2] == "b"
    assert sorted(subproblem_results([Sub(0)], ["a"])) == [0]
    with pytest.raises(ValueError):
        subproblem_results([Sub(0)], ["a", "b"])


def test_sizes_and_activity_traces_without_the_outcome(tmp_path: Path) -> None:
    """trial_shape and trial_ls give, bit for bit, what the assembled outcome gives.

    That holds for one file or one per subproblem, and they give None where the outcome has no
    activity.
    """
    from giant_python.extraction.raster.results import trial_ls, trial_shape

    rec, res = record(), solved()
    write_results(tmp_path / "all.h5", rec, res, attrs())
    parts = []
    for k in res:
        f = tmp_path / f"s{k}.h5"
        write_results(f, rec, {k: res[k]}, attrs())
        parts.append(f)
    ref = trial_outcome([read_results(tmp_path / "all.h5")], SolverParams())
    for files in ([tmp_path / "all.h5"], parts[::-1]):
        size = trial_shape(files)
        assert size.n_frames == N_T and size.n_global == 2
        assert size.trace_shape == (2, N_T)
        ls, snr = trial_ls(files, 0)
        assert ls.dtype == ref.activity.ls.dtype
        assert ls.tobytes() == ref.activity.ls[0].tobytes()
        assert snr.tobytes() == ref.activity.snr.tobytes()
    write_results(tmp_path / "n.h5", rec, {}, attrs(extracted=0))
    assert trial_ls([tmp_path / "n.h5"]) is None
    size = trial_shape([tmp_path / "n.h5"])
    assert size.trace_shape is None and size.n_frames == N_T


def _with(r: SubproblemResult, **kw: object) -> SubproblemResult:
    """Return a SubproblemResult with some fields replaced.

    Parameters
    ----------
    r : SubproblemResult
        The result to copy.
    **kw : object
        The fields to replace, by name.

    Returns
    -------
    SubproblemResult
        A copy of r with the fields in kw replaced.
    """
    from dataclasses import replace

    return replace(r, **kw)


def _image(
    res: dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]],
) -> dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]:
    """Return results with F0 images, that of subproblem 1 of the wrong size.

    Parameters
    ----------
    res : dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]
        For each subproblem index, its pixels, its sources and its result.

    Returns
    -------
    dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]
        res with an F0 image on each result, that of subproblem 1 with one pixel.
    """
    out = {k: (p, s, _with(x, f0_image=np.zeros((2, p.size)))) for k, (p, s, x) in res.items()}
    p, s, x = out[1]
    out[1] = (p, s, _with(x, f0_image=np.zeros((2, 1))))
    return out


def _sub(
    res: dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]],
    k: int,
    pix: npt.ArrayLike | None = None,
    src: npt.ArrayLike | None = None,
    **kw: object,
) -> dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]:
    """Return results with subproblem k's placement or fields replaced.

    Parameters
    ----------
    res : dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]
        For each subproblem index, its pixels, its sources and its result.
    k : int
        The subproblem to change.
    pix : array_like, optional
        New pixels of subproblem k (default: unchanged).
    src : array_like, optional
        New sources of subproblem k (default: unchanged).
    **kw : object
        Fields of the result of subproblem k to replace, by name.

    Returns
    -------
    dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]
        A copy of res with subproblem k changed.
    """
    out = dict(res)
    p, s, r = res[k]
    out[k] = (
        p if pix is None else np.asarray(pix),
        s if src is None else np.asarray(src),
        _with(r, **kw),
    )
    return out


_R1 = solved()[1][2]
# one file of all subproblems, with one thing wrong: results, record
_BAD = {
    "negative source": lambda res: _sub(res, 1, src=[-1, 2]),
    "source out of range": lambda res: _sub(res, 1, src=[1, N_SRC]),
    "repeated pixels": lambda res: _sub(res, 1, pix=[3, 3, 5]),
    "too few sources": lambda res: _sub(res, 1, src=[1]),
    "ls of other frames": lambda res: _sub(res, 1, ls=_R1.ls[..., :-1]),
    "events of other channels": lambda res: _sub(res, 0, events=_R1.ls[:1]),
    "snr of other sources": lambda res: _sub(res, 1, snr=_R1.snr[:1]),
    "f0 image of other pixels": _image,
}
_BAD_DISCARD = {"empty discard": 0, "discard of other frames": 3}


def _reshaped(
    n_ch: int = 2, n_t: int = N_T, n_src: int | None = None, fp3: bool = False
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]], TrialRecord]:
    """Return results of every subproblem with n_ch channels, and the matching record.

    The results have n_t frames, n_src sources each (default: as solved), footprints with
    a third axis if fp3.

    Parameters
    ----------
    n_ch : int, default 2
        Number of channels.
    n_t : int, default N_T
        Number of frames.
    n_src : int, optional
        Number of sources of each subproblem (default: as solved).
    fp3 : bool, default False
        Whether the footprints have a third axis.

    Returns
    -------
    dict[int, tuple[np.ndarray, np.ndarray, SubproblemResult]]
        For each subproblem index, its pixels, its sources and its result.
    TrialRecord
        The record that matches the results.
    """
    res, rec = solved(), record()
    out = {}
    for k, (pix, src, r) in res.items():
        src = src if n_src is None else src[:n_src]
        m = src.size
        fp = np.ones((pix.size, m, 1) if fp3 else (pix.size, m))
        traces = np.ones((n_ch, m, n_t))
        out[k] = (
            pix,
            src,
            _with(
                r,
                footprints=fp,
                events=traces,
                ls=traces + 0,
                f0=traces + 0,
                snr=np.ones(m),
            ),
        )
    if n_t != N_T:
        rec = TrialRecord(
            frame_lines=np.arange(n_t),
            discard=np.zeros(n_t, bool),
            global_f=np.zeros((2, n_t)),
            roi_f=np.zeros((3, 2, n_t)),
            roi_fsvd=np.zeros((3, 2, n_t)),
        )
    return out, rec


# layouts the solve stage does not write (built by hand): results, record
# and attributes
_ODD = {
    "no frames": lambda: (*_reshaped(n_t=0), {}),
    "no sources": lambda: (*_reshaped(n_src=0), {"n_sources": 0}),
    "three-dimensional footprints": lambda: (*_reshaped(fp3=True), {}),
    "no channels": lambda: (*_reshaped(n_ch=0), {}),
    "negative subproblems": lambda: (*_reshaped(), {"n_subproblems": -1}),
    "negative pixels": lambda: (*_reshaped(), {"n_pixels": -1}),
    "negative sources": lambda: (*_reshaped(), {"n_sources": -1}),
}


def _float_sources(h: h5py.File) -> None:
    """Store subproblem 1's sources as floats (write_results writes integers).

    Parameters
    ----------
    h : h5py.File
        The results file to change.
    """
    del h["subproblems/1/sources"]
    h["subproblems/1/sources"] = np.array([1.0, 2.0])


# (file to change, its subproblems, the change), after a file of 0 and 1
_EDITS = {
    "unsupported version": (
        (0, 1, 2),
        lambda h: h.attrs.__setitem__("format_version", 99),
    ),
    "not a results file": (
        (0, 1, 2),
        lambda h: h.attrs.__setitem__("format", "other"),
    ),
    "dataset missing": ((2,), lambda h: h.__delitem__("subproblems/2/f0")),
    "record dataset missing": (
        (0, 1, 2),
        lambda h: h.__delitem__("trial/roi_fsvd"),
    ),
    "info not JSON": (
        (0, 1, 2),
        lambda h: h["subproblems/1"].attrs.__setitem__("info", "{"),
    ),
    "non-integer sources": ((0, 1, 2), _float_sources),
    "attribute missing": (
        (0, 1, 2),
        lambda h: h.attrs.__delitem__("n_pixels"),
    ),
}
# each file: (its subproblems, attributes); "other" is subproblem 1 solved
# differently, "moved" subproblem 2 placed elsewhere
_SPLITS = {
    "empty first shard": [((), {}), ((0, 1), {}), ((2,), {})],
    "shards in any order": [((2,), {}), ((), {}), ((0, 1), {})],
    "equal duplicates": [((0, 1, 2), {}), ((2,), {})],
    "not extracted, empty": [((), {"extracted": 0})] * 2,
    "no subproblems": [((), {"n_subproblems": 0})],
    "missing subproblem": [((0, 1), {})],
    "every shard empty": [((), {}), ((), {})],
    "no files": [],
    "container": [((0, 1), {}), ((2,), {"container": 7})],
    "container_hash": [((0, 1), {}), ((2,), {"container_hash": 7})],
    "n_subproblems": [((0, 1), {}), ((2,), {"n_subproblems": 7})],
    "solve settings": [
        ((0, 1), {"solve_settings": "x"}),
        ((2,), {"solve_settings": "y"}),
    ],
    "conflicting duplicates": [((0, 1), {}), (("other", 2), {})],
    "moved duplicate": [((0, 1, 2), {}), (("moved",), {})],
}


def _shards(tmp_path: Path, case: str) -> list[Path]:
    """Return the results files of one of the cases of the shortcuts test.

    The cases are those of :func:`test_shortcuts_accept_and_reject_what_the_assembly_does`.

    Parameters
    ----------
    tmp_path : Path
        Directory in which to write the files.
    case : str
        Name of the case.

    Returns
    -------
    list[Path]
        The results files of the case, in the order in which they are given to the assembly.
    """
    import h5py

    rec, res = record(), solved()
    res["other"] = (1, solved(seed=5)[1])
    res["moved"] = (2, (res[2][0], np.array([2]), res[2][2]))

    def put(
        name: str,
        keys: tuple,
        rec: TrialRecord = rec,
        results: dict = res,
        **kw: object,
    ) -> Path:
        """Return a results file of the subproblems keys, written.

        Parameters
        ----------
        name : str
            File name, in tmp_path.
        keys : tuple
            Keys of results of the subproblems in the file.
        rec : TrialRecord, default the record of the case
            The trial record to write.
        results : dict, default the solved subproblems
            The subproblems to choose from.
        **kw : object
            Attributes of the file that replace the defaults of :func:`attrs`.

        Returns
        -------
        Path
            The file written.
        """
        sub = dict(results[k] if isinstance(k, str) else (k, results[k]) for k in keys)
        write_results(tmp_path / name, rec, sub, attrs(**kw))
        return tmp_path / name

    if case in _SPLITS:
        return [put(f"s{i}.h5", keys, **kw) for i, (keys, kw) in enumerate(_SPLITS[case])]
    if case in _EDITS:
        keys, edit = _EDITS[case]
        f = put("edited.h5", keys)
        with h5py.File(f, "a") as h:
            edit(h)
        return [put("a.h5", (0, 1)), f] if keys == (2,) else [f]
    if case in _ODD:
        odd, rec, kw = _ODD[case]()
        return [put("all.h5", (0, 1, 2), rec=rec, results=odd, **kw)]
    if case in _BAD_DISCARD:
        n = _BAD_DISCARD[case]
        rec = TrialRecord(**{**rec.__dict__, "discard": np.zeros(n, bool)})
        return [put("all.h5", (0, 1, 2), rec=rec)]
    return [put("all.h5", (0, 1, 2), results=_BAD[case](solved()))]


@pytest.mark.parametrize(
    "case",
    [
        "empty first shard",
        "shards in any order",
        "equal duplicates",
        "not extracted, empty",
        "no subproblems",
        "missing subproblem",
        "every shard empty",
        "no files",
        "unsupported version",
        "not a results file",
        "container",
        "container_hash",
        "n_subproblems",
        "solve settings",
        "conflicting duplicates",
        "moved duplicate",
        "dataset missing",
        "record dataset missing",
        "info not JSON",
        "attribute missing",
        "negative source",
        "source out of range",
        "repeated pixels",
        "too few sources",
        "non-integer sources",
        "ls of other frames",
        "events of other channels",
        "snr of other sources",
        "f0 image of other pixels",
        "empty discard",
        "discard of other frames",
        "no frames",
        "no sources",
        "three-dimensional footprints",
        "no channels",
        "negative subproblems",
        "negative pixels",
        "negative sources",
    ],
)
def test_shortcuts_accept_and_reject_what_the_assembly_does(tmp_path: Path, case: str) -> None:
    """trial_shape and trial_ls give what the assembled trial gives.

    That holds for any split of the subproblems over the files (an empty shard first,
    any order, equal duplicates), and where trial_outcome raises they
    raise the same exception with the same message (interrupted dispatch,
    file version, containers, settings, conflicting duplicates,
    placements, shapes, discard mask).
    """
    from giant_python.extraction.raster.results import (
        TrialShape,
        trial_ls,
        trial_shape,
    )

    files = _shards(tmp_path, case)
    p = SolverParams()

    def outcome() -> tuple[TrialOutcome | None, Exception | None]:
        """Return what the full assembly gives or raises.

        Returns
        -------
        tuple[TrialOutcome | None, Exception | None]
            The assembled outcome and None, or None and the exception the assembly raised.
        """
        try:
            return trial_outcome([read_results(f) for f in files], p), None
        except Exception as exc:  # noqa: BLE001 (compared below)
            return None, exc

    ref, err = outcome()
    for got in (lambda: trial_shape(files, p), lambda: trial_ls(files, 0)):
        if err is not None:
            with pytest.raises(type(err)) as info:
                got()
            assert str(info.value) == str(err)
    if err is not None:
        return
    assert trial_shape(files, p) == TrialShape.of(ref)
    ls = trial_ls(files, 0)
    if ref.activity is None:
        assert ls is None
        return
    assert ls[0].tobytes() == ref.activity.ls[0].tobytes()
    assert ls[1].tobytes() == ref.activity.snr.tobytes()
    assert trial_ls(files, 1)[0].tobytes() == ref.activity.ls[1].tobytes()


def test_shortcuts_read_no_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """trial_shape reads none of the record's data and no traces or footprints.

    It reads only indices, placements and shapes; trial_ls reads, of
    the data, only the discard mask and each subproblem's ls of the one
    channel and snr. Neither assembles the trial.
    """
    import h5py

    from giant_python.extraction.raster import results
    from giant_python.extraction.raster.results import trial_ls, trial_shape

    rec, res = record(), solved()
    files = []
    for k in res:
        write_results(tmp_path / f"s{k}.h5", rec, {k: res[k]}, attrs())
        files.append(tmp_path / f"s{k}.h5")

    def no_assembly(*args: object, **kw: object) -> None:
        """Fail: the full assembly must not be needed.

        Parameters
        ----------
        *args : object
            Ignored.
        **kw : object
            Ignored.

        Raises
        ------
        AssertionError
            Always.
        """
        raise AssertionError("assembled")

    monkeypatch.setattr(results, "trial_outcome", no_assembly)
    read = []
    get = h5py.Dataset.__getitem__

    def spy(self: h5py.Dataset, key: object) -> object:
        """Return the data of a dataset, and record which dataset and selection were read.

        Parameters
        ----------
        self : h5py.Dataset
            The dataset read.
        key : object
            The selection.

        Returns
        -------
        object
            What ``h5py.Dataset.__getitem__`` gives for key.
        """
        read.append((self.name.split("/")[-1], key))
        return get(self, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    trial_shape(files)
    assert {name for name, _ in read} == {"index", "pixels", "sources"}
    for channel in (0, 1):
        read.clear()
        trial_ls(files, channel)
        assert {name for name, _ in read} == {
            "index",
            "pixels",
            "sources",
            "discard",
            "ls",
            "snr",
        }
        # of ls, the one channel only, once per subproblem
        assert [key for name, key in read if name == "ls"] == [channel] * 3


def test_traces_come_from_the_files_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A shard replaced after trial_ls has checked the files does not mix in.

    The shard is replaced (as silo-solve publishes one, by renaming) after
    trial_ls has checked the files and before it reads their traces. The traces
    are trial_outcome's of the file versions that
    were checked, while the pair with the new version is one that
    trial_outcome rejects.
    """
    import os

    from giant_python.extraction.raster import results
    from giant_python.extraction.raster.results import trial_ls

    rec, res, other = record(), solved(), solved(seed=5)
    a, b, new = tmp_path / "a.h5", tmp_path / "b.h5", tmp_path / "new.h5"
    write_results(a, rec, {0: res[0], 1: res[1]}, attrs(solve_settings="x"))
    write_results(b, rec, {2: res[2]}, attrs(solve_settings="x"))
    write_results(new, rec, {2: other[2]}, attrs(solve_settings="y"))
    p = SolverParams()
    ref = trial_outcome([read_results(a), read_results(b)], p)
    with pytest.raises(ValueError, match="different settings"):
        trial_outcome([read_results(a), read_results(new)], p)
    checked = results._check_entries

    def replace_after(*args: object) -> tuple[int, int] | None:
        """Check, then publish the new version of shard b.

        Parameters
        ----------
        *args : object
            Passed to _check_entries.

        Returns
        -------
        tuple[int, int] | None
            What _check_entries gives for args, from the version checked.
        """
        got = checked(*args)
        os.replace(new, b)
        return got

    monkeypatch.setattr(results, "_check_entries", replace_after)
    ls, snr = trial_ls([a, b], 0)
    assert ls.tobytes() == ref.activity.ls[0].tobytes()
    assert snr.tobytes() == ref.activity.snr.tobytes()
    monkeypatch.setattr(results, "_check_entries", checked)
    with pytest.raises(ValueError, match="different settings"):
        trial_ls([a, b], 0)

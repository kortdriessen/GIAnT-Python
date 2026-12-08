"""The spine_summary file: everything the spine-size viewer and later analyses need.

Everything comes from one run, in one compact HDF5 file.

Layout (row-major, numpy orientation; images (trials, rows, cols) in the
run's consensus frame, zero-based coordinates)::

    /                     attrs: format, format_version, code_version,
                          created, run_dir, settings (JSON), inputs (JSON),
                          report (JSON: per path the counts of the readout
                          and the windows images leave without a value,
                          and its notes)
    /Path<n>/             attrs: rows, cols, n_trials, activity_channel
                          (one-based file channel of the run's activity),
                          primary_image (the image whose tests make the
                          calls; :func:`~giant_python.spine.qc.primary_image`)
      trials/table_index  (T,) zero-based trial of the trial table
      trials/acquisition  (T,) acquisition trial number (from the raw file)
      trials/num_frames   (T,) extraction frames of the run (0 = not
                          extracted)
      reference/mean_im   (C, H, W) the run's mean image
      reference/act_im    (H, W) the run's activity image
      images/<name>       (T, H, W) float32 per-trial images; attrs: source,
                          units, covers ('field': sets the windows;
                          'fitted': values only at the pixels SILo
                          fitted); n_frames (T,) where known; for f0_net
                          untrimmed (T,): trials averaged whole, too short
                          for the trim. mean_ch<c>
                          and f0_silo_ch<c> are of file channel <c>
                          (one-based; the activity channel is the group's
                          activity_channel); f0_net and f0_gain are
                          of the channel the baselines were predicted from
      unimaged            (T, H, W) uint8 pixels a trial did not image although
                          its images had values there (left out of
                          every image; absent when not looked for)
      valid               (H, W) uint8 pixels the windows are restricted to
      rois/<set>/...      ids, labels, rows, cols, ptr, index, weight
                          (:class:`~giant_python.spine.rois.RoiSet`)
      readout/<set>/<name>      (T, R) readout of image <name>
      readout/<set>/n_pixels    (R,) valid pixels per window
      readout/sources/weight_kept  (R,) share of each footprint's weight on
                                the valid pixels (sizes NaN below the
                                min_window setting)
      readout/sources/align_px  (R,) the window's motion beyond each
                                trial's overall shift, spread across the
                                trials used (pixels;
                                :func:`~giant_python.spine.qc.window_motion`)
      readout/user_any/<name>   (T, R) user ROIs as GIAnT-MATLAB's
                                user_rois/per_trial_F0 (every pixel with a
                                value in the trial)
      readout/user_any/coverage_<name>  (T, R) share of the ROI's pixels
      normalized/<set>/<name>   (T, R) norm_log of the readout, over
                                the trials in which the image has values;
                                its per-trial median is over the windows
                                in ok that the image covers in all of
                                them (all of ok unless the image has
                                values only at the fitted pixels)
      normalized/<set>/ok       (R,) windows in the per-trial median:
                                positive readouts in every trial used, in
                                every image that covers them
      activity/<set>/<name>     (T, R) per-trial activity (sources)
      trends/<set>/<name>/      trend tests of normalized/<set>/<name>
                                (:mod:`~giant_python.spine.trends`);
                                attrs: n_perm, fdr_q, max_brief, seed,
                                min_change, var_share (of the shared
                                mode), structural_image (with
                                structural_d)
        trials                  (T',) zero-based trials tested (the
                                image's trials with values)
        blocks                  (T,) block of consecutive acquisition
                                numbers (-1: not tested)
        tested                  (R,) sources tested (in ok and
                                covered in every trial tested)
        step_t, step_d          (R,) step statistic and size (log units)
        step_after              (R,) zero-based trial after which the
                                step falls (-1: not tested, or no split
                                with a non-zero statistic)
        step_p, step_q          (R,) permutation p, BH q-value (per path)
        brief_t, brief_d        (R,) transient-change statistic and size
        brief_first, brief_len  (R,) its first trial (zero-based) and
                                number of trials (-1 and 0 without a
                                run; -1 and -1 when not tested)
        brief_p, brief_q        (R,)
        resid_t, resid_d, resid_after, resid_p, resid_q
                                (R,) the step test beyond the shared
                                trend
        shared_v                (T,) the shared trend (unit vector over
                                the trials tested, NaN elsewhere)
        shared_loading, shared_r  (R,) each source's part of it and the
                                correlation of its sizes with it
        call                    (R,) bool: resid_q <= fdr_q and a relative
                                change |exp(resid_d) - 1| >= min_change
        structural_d            (R,) the structural channel's change
                                beyond its trend at this image's
                                resid_after split (log units; images other
                                than the structural one, when the run has
                                a channel other than the activity channel)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import h5py
import numpy as np

from .rois import RoiSet

FORMAT = "giant_python.spine_summary"
FORMAT_VERSION = 4

_IMAGE_OPTS = {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _code_version() -> str:
    """Return the installed GIAnT-Python version.

    Returns
    -------
    str
        The installed giant-python version, "unknown" if it is not installed as a
        package.
    """
    try:
        from importlib.metadata import version

        return version("giant-python")
    except Exception:  # pragma: no cover - not installed as a package
        return "unknown"


def write_roiset(g: h5py.Group, rois: RoiSet) -> None:
    """Store an :class:`RoiSet` in a group."""
    g.attrs["kind"] = rois.kind
    g.attrs["meta"] = json.dumps(rois.meta)
    g["ids"] = rois.ids
    g["labels"] = np.asarray(rois.labels, dtype=h5py.string_dtype())
    g["rows"] = rois.rows
    g["cols"] = rois.cols
    g["ptr"] = rois.ptr
    g.create_dataset("index", data=rois.index, **_IMAGE_OPTS)
    g.create_dataset("weight", data=rois.weight.astype(np.float32))


def read_roiset(g: h5py.Group, shape: tuple) -> RoiSet:
    """Read an :class:`RoiSet` stored by :func:`write_roiset`.

    Returns
    -------
    RoiSet
        The ROI set stored in the group, on the image shape.
    """
    labels = [x.decode() if isinstance(x, bytes) else str(x) for x in g["labels"][()]]
    return RoiSet(
        kind=str(g.attrs["kind"]),
        shape=tuple(shape),
        ids=g["ids"][()],
        labels=labels,
        rows=g["rows"][()],
        cols=g["cols"][()],
        ptr=g["ptr"][()],
        index=g["index"][()],
        weight=g["weight"][()].astype(np.float64),
        meta=json.loads(g.attrs.get("meta", "{}")),
    )


def _attr_str(v: object) -> str | None:
    """Decode a string attribute as str (None when absent).

    Returns
    -------
    str or None
        The decoded string, None when the attribute is absent.
    """
    if v is None:
        return None
    return v.decode() if isinstance(v, bytes) else str(v)


def _write_root_attrs(
    f: h5py.File,
    settings: dict,
    inputs: dict,
    run_dir: str | Path,
    report: dict | None,
) -> None:
    """Write the file's attributes.

    Format, provenance, settings, inputs and the readout's report.
    """
    f.attrs["format"] = FORMAT
    f.attrs["format_version"] = FORMAT_VERSION
    f.attrs["code_version"] = _code_version()
    f.attrs["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    f.attrs["run_dir"] = str(run_dir)
    f.attrs["settings"] = json.dumps(settings, sort_keys=True)
    f.attrs["inputs"] = json.dumps(inputs, sort_keys=True, default=str)
    if report is not None:
        f.attrs["report"] = json.dumps(report, sort_keys=True, default=str)


def _write_trends(g: h5py.Group, trends: dict) -> None:
    """Store the trend tests (set -> image -> {arrays, attrs}) of a path."""
    for set_name, per_image in trends.items():
        for name, rec in per_image.items():
            t = g.create_group(f"trends/{set_name}/{name}")
            for k, arr in rec["arrays"].items():
                t[k] = np.asarray(arr)
            for k, v in rec["attrs"].items():
                t.attrs[k] = v


def _write_path_attrs(g: h5py.Group, p: dict) -> None:
    """Write a path group's attributes.

    Frame size, trials, activity channel and default image.
    """
    g.attrs["rows"], g.attrs["cols"] = p["shape"]
    g.attrs["n_trials"] = len(p["trials"]["table_index"])
    g.attrs["activity_channel"] = int(p.get("activity_channel", 1))
    if p.get("primary_image"):
        g.attrs["primary_image"] = str(p["primary_image"])


def _write_unimaged(g: h5py.Group, unimaged: np.ndarray | None) -> None:
    """Store a path's not-imaged pixels (nothing when not looked for)."""
    if unimaged is None:
        return
    un = np.asarray(unimaged, np.uint8)
    g.create_dataset("unimaged", data=un, chunks=(1,) + un.shape[1:], **_IMAGE_OPTS)


def write_product(
    path: str | Path,
    paths: dict,
    settings: dict,
    inputs: dict,
    run_dir: str | Path,
    report: dict | None = None,
) -> None:
    """Write a spine_summary file.

    Parameters
    ----------
    path : str or Path
        Output file (overwritten).
    paths : dict
        Per imaging path number, a dict with shape, trials (dict of
        arrays), reference (dict), images (name -> (stack, attrs)),
        valid, rois (set -> RoiSet), readout (set -> name ->
        array), normalized (set -> name -> array, plus ok),
        activity (set -> name -> array) and optionally trends
        (set -> name -> {arrays: name -> array, attrs: dict}),
        activity_channel and primary_image.
    settings, inputs : dict
        JSON-serializable records of the settings and the input files.
    run_dir : str or Path
        The run the readout was made from.
    report : dict, optional
        JSON-serializable report of the readout (stored as is).
    """
    with h5py.File(path, "w") as f:
        _write_root_attrs(f, settings, inputs, run_dir, report)
        for n, p in sorted(paths.items()):
            g = f.create_group(f"Path{n}")
            _write_path_attrs(g, p)
            for k, v in p["trials"].items():
                g[f"trials/{k}"] = np.asarray(v)
            for k, v in p["reference"].items():
                g.create_dataset(
                    f"reference/{k}",
                    data=np.asarray(v, np.float32),
                    **_IMAGE_OPTS,
                )
            for name, (stack, attrs) in p["images"].items():
                stack = np.asarray(stack, np.float32)
                d = g.create_dataset(
                    f"images/{name}",
                    data=stack,
                    chunks=(1,) + stack.shape[1:],
                    **_IMAGE_OPTS,
                )
                for ak, av in attrs.items():
                    d.attrs[ak] = av if not isinstance(av, dict) else json.dumps(av)
            g.create_dataset("valid", data=np.asarray(p["valid"], np.uint8), **_IMAGE_OPTS)
            _write_unimaged(g, p.get("unimaged"))
            for set_name, rois in p["rois"].items():
                write_roiset(g.create_group(f"rois/{set_name}"), rois)
            for group in ("readout", "normalized", "activity"):
                for set_name, arrays in p.get(group, {}).items():
                    for name, arr in arrays.items():
                        g[f"{group}/{set_name}/{name}"] = np.asarray(arr)
            _write_trends(g, p.get("trends", {}))


def read_product(path: str | Path) -> dict:
    """Read a spine_summary file into nested dicts (images included).

    Returns
    -------
    dict
        attrs (with settings and inputs decoded) and, per path
        number, the groups of :func:`write_product` (rois as
        :class:`RoiSet`; trends as set -> name -> arrays, with the
        group's attributes under attrs).

    Raises
    ------
    ValueError
        If the file is not a spine_summary file.
    """
    out: dict = {"paths": {}}
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != FORMAT:
            raise ValueError(f"{path} is not a spine_summary file")
        attrs = {k: f.attrs[k] for k in f.attrs}
        attrs["settings"] = json.loads(attrs.get("settings", "{}"))
        attrs["inputs"] = json.loads(attrs.get("inputs", "{}"))
        attrs["report"] = json.loads(attrs.get("report", "{}"))
        out["attrs"] = attrs
        for key in f:
            if not key.startswith("Path"):
                continue
            g = f[key]
            shape = (int(g.attrs["rows"]), int(g.attrs["cols"]))
            p: dict = {
                "shape": shape,
                "activity_channel": int(g.attrs.get("activity_channel", 1)),
                "primary_image": _attr_str(g.attrs.get("primary_image")),
            }
            for grp in ("trials", "reference", "images"):
                p[grp] = {k: g[grp][k][()] for k in g.get(grp, {})}
            p["image_attrs"] = {k: dict(g["images"][k].attrs) for k in g.get("images", {})}
            p["valid"] = g["valid"][()].astype(bool)
            if "unimaged" in g:
                p["unimaged"] = g["unimaged"][()].astype(bool)
            p["rois"] = {k: read_roiset(g["rois"][k], shape) for k in g.get("rois", {})}
            for grp in ("readout", "normalized", "activity"):
                p[grp] = {s: {k: g[grp][s][k][()] for k in g[grp][s]} for s in g.get(grp, {})}
            p["trends"] = {
                s: {
                    name: dict({k: t[k][()] for k in t}, attrs=dict(t.attrs))
                    for name, t in g["trends"][s].items()
                }
                for s in g.get("trends", {})
            }
            out["paths"][int(key[4:])] = p
    return out

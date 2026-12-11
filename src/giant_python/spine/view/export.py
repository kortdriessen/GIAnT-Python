"""giant spine export-html: one self-contained page of a spine_summary file.

For reading away from the data (a private web page, a file to send).

The page is the viewer's own (:mod:`.server`'s page.html) with the data
embedded, gzip-compressed and base64-encoded: per path the sources' sizes,
trend tests and marks; the field's mean of trials in each image (image and
change views) and the activity image; and, for selected sources, their
windows and per-trial crops. Images are stored as uint8 codes per layer
(value = offset + scale * code, 255 = NaN): the image view between its
0.05th and 99.95th percentiles, changes between -50% and +50%, brightness
between 0 and 1. Trials other than the mean, and crops of other sources,
are not in the page; the page says so where they would be.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path

import numpy as np

from .data import SpineStore
from .server import PAGE, json_safe, product_args

# the largest page an Artifact takes
MAX_BYTES = 16 * 1024 * 1024
_PREFER = ("f0_gain", "f0_net", "f0_silo_ch1", "mean_ch1")


def field_key(n: int, image: str, trial: int, view: str, vs: str) -> str:
    """Key of a field image in the page's data (as the page's fieldKey).

    Returns
    -------
    str
        The key.
    """
    if view == "activity":
        return f"{n}||-1|activity|"
    v = vs if view == "change" and trial >= 0 else ""
    return f"{n}|{image}|{trial}|{view}|{v}"


def crop_key(n: int, k: int, image: str, view: str, vs: str) -> str:
    """Key of a source's crops in the page's data.

    Returns
    -------
    str
        The key.
    """
    return f"{n}|{k}|{image}|{view}|{vs if view == 'change' else ''}"


def _pack_layer(a: np.ndarray, lo: float | None = None, hi: float | None = None) -> dict:
    """One layer as uint8 codes (255 = NaN) with offset and scale.

    Returns
    -------
    dict
        offset and scale of the codes and b64, the base64 of the uint8 codes.
    """
    a = np.asarray(a, np.float32)
    fin = np.isfinite(a)
    if lo is None or hi is None:
        v = a[fin]
        lo, hi = (
            (float(np.percentile(v, 0.05)), float(np.percentile(v, 99.95)))
            if v.size
            else (0.0, 1.0)
        )
    if not hi > lo:
        hi = lo + 1.0
    scale = (hi - lo) / 254.0
    with np.errstate(invalid="ignore"):
        q = np.clip(np.round((a - lo) / scale), 0, 254)
    q = np.where(fin, q, 255).astype(np.uint8)
    return {
        "offset": float(lo),
        "scale": float(scale),
        "b64": base64.b64encode(q.tobytes()).decode("ascii"),
    }


def pack(arr: np.ndarray, kind: str) -> dict:
    """Pack an array (layers, ...) for the page.

    kind 'image' (one layer, percentile range), 'change' (relative
    change and brightness) or 'activity' (z, -5 to 30).

    Returns
    -------
    dict
        shape (of arr) and layers, the packed layers (see :func:`_pack_layer`).
    """
    arr = np.asarray(arr, np.float32)
    if kind == "change":
        layers = [_pack_layer(arr[0], -0.5, 0.5), _pack_layer(arr[1], 0, 1)]
    elif kind == "activity":
        layers = [_pack_layer(arr[0], -5.0, 30.0)]
    else:
        layers = [_pack_layer(arr[0])]
    return {"shape": list(arr.shape), "layers": layers}


def primary_image(names: Collection[str], recorded: str | None = None) -> str | None:
    """Choose the image the table leads with (the viewer's default).

    The summary's own default (recorded, its primary_image) when it
    has sizes for it, else the first of the preferred images.

    Returns
    -------
    str or None
        The image name, or None when there are no images.
    """
    if recorded and recorded in names:
        return recorded
    for nm in _PREFER:
        if nm in names:
            return nm
    return min(names) if names else None


def pick_sources(src: dict, image: str | None, top: int) -> list:
    """Source indices for the crops: the marked ones and top more.

    The calls of image first, then the smallest q over its step, brief
    and beyond-trend tests; ties (q at the floor of the permutations) go
    to the larger statistic among the tests that give that q.

    Returns
    -------
    list
        The distinct source indices (marked ones first), without repeats.
    """
    picked = [int(k) for k in src.get("marks", {}).get("by_source", {})]
    tr = src.get("trends", {}).get(image) if image else None
    if tr and top > 0:

        def arr(key: str, missing: float) -> np.ndarray:
            """Return a per-source list as floats, None and NaN as missing.

            Infinite statistics stay infinite.

            Returns
            -------
            np.ndarray
                The per-source values as floats.
            """
            v = np.array([np.nan if x is None else x for x in tr[key]], float)
            return np.where(np.isnan(v), missing, v)

        tests = ("step", "brief", "resid")
        q = np.stack([arr(f"{t}_q", np.inf) for t in tests])
        t_abs = np.stack([np.abs(arr(f"{t}_t", 0.0)) for t in tests])
        # the smallest q, and the largest statistic among the tests at it
        q_best = q.min(axis=0)
        t_best = np.where(q == q_best[None, :], t_abs, -np.inf).max(axis=0)
        call = np.array([bool(x) for x in tr.get("call", [False] * len(q_best))])
        order = np.lexsort((-t_best, q_best, ~call))
        marked = set(picked)
        picked += [int(k) for k in order if np.isfinite(q_best[k]) and int(k) not in marked][:top]
    seen: list = []
    for k in picked:
        if k not in seen:
            seen.append(k)
    return seen


def _select_paths(available: dict, paths: Iterable[int], product: str | Path) -> dict:
    """Select the requested paths of a summary (ValueError for one it lacks).

    Returns
    -------
    dict
        The entries of available for the requested paths.

    Raises
    ------
    ValueError
        If a requested path is not in available.
    """
    unknown = [n for n in paths if n not in available]
    if unknown:
        raise ValueError(
            f"{Path(product).name} has no path(s) "
            f"{', '.join(str(n) for n in unknown)} (it has "
            f"{', '.join(str(n) for n in available)})"
        )
    return {n: available[n] for n in paths}


def _crop_images(names: list, crop_images: Sequence[str] | None) -> list:
    """Choose the images a path's crops are made in.

    Those asked for that the path has (none of them: no crops), else its F0
    images, else all.

    Returns
    -------
    list
        The image names the crops are made in.
    """
    if crop_images:
        return [x for x in crop_images if x in names]
    return [x for x in names if x.startswith("f0")] or names


def _check_choices(
    store: SpineStore,
    paths: dict,
    sources: Sequence[int] | None,
    crop_images: Sequence[str] | None,
    product: str | Path,
) -> None:
    """Refuse source numbers and crop images that none of the chosen paths has.

    Raises ValueError, rather than writing a page without them.

    Raises
    ------
    ValueError
        If a requested crop image or source number is in none of the chosen paths.
    """
    name = Path(product).name
    if crop_images:
        have = {x["name"] for info in paths.values() for x in info["images"]}
        bad = [x for x in crop_images if x not in have]
        if bad:
            raise ValueError(
                f"{name} has no image(s) {', '.join(bad)} (it has {', '.join(sorted(have))})"
            )
    if sources:
        have = set()
        for n in paths:
            have |= {int(i) + 1 for i in store.sources(0, n).get("ids", [])}
        bad = [s for s in sources if s not in have]
        if bad:
            raise ValueError(
                f"{name} has no source(s) {', '.join(str(s) for s in bad)} in the chosen paths"
            )


def export_html(
    product: str | Path,
    out: str | Path,
    paths: Sequence[int] | None = None,
    sources: Sequence[int] | None = None,
    top: int = 30,
    crop_images: Sequence[str] | None = None,
    marks: str | Path | None = None,
    title: str | None = None,
    name: str | None = None,
    crop_half: int = 9,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Write one self-contained viewer page of a spine_summary file.

    Parameters
    ----------
    product : str or Path
        The spine_summary file.
    out : str or Path
        The page to write.
    paths : list of int, optional
        Paths to include (default: all).
    sources : list of int, optional
        One-based source numbers to include crops of (default: the marked
        sources and the top by q).
    top : int
        Sources with the smallest q added per path when sources is not
        given.
    crop_images : list of str, optional
        Images of the crops (default: the F0 images, else all).
    marks : str or Path, optional
        Marks CSV whose marks are shown (not editable in the page).
    title, name : str, optional
        The page's title and the product's name on it.
    crop_half : int
        Half-width of the crops, px.
    progress : callable, optional
        Called with a message string.

    Returns
    -------
    dict
        The output file, its size, and the sources included per path.
    """
    say = progress or (lambda msg: None)
    store = SpineStore([(name, product)], marks, crop_half=crop_half)
    pr = store.products[0]
    meta = store.meta()
    pm = meta["products"][0]
    if paths:
        pm["paths"] = _select_paths(pm["paths"], paths, product)
    data: dict = {
        "meta": meta,
        "sources": {},
        "fields": {},
        "rois": {},
        "crops": {},
    }
    meta["marks_file"] = None
    _check_choices(store, pm["paths"], sources, crop_images, product)
    included = {}
    for n, info in pm["paths"].items():
        src = store.sources(0, n)
        data["sources"][n] = src
        names = [x["name"] for x in info["images"]]
        for image in names:
            say(f"Path{n}: {image}")
            data["fields"][field_key(n, image, -1, "image", "")] = pack(
                pr.field(n, image, -1, "image", ""), "image"
            )
            data["fields"][field_key(n, image, -1, "change", "")] = pack(
                pr.field(n, image, -1, "change", "average"), "change"
            )
        if info["has_activity_image"]:
            data["fields"][field_key(n, "", -1, "activity", "")] = pack(
                pr.field(n, "", -1, "activity", ""), "activity"
            )
        if src.get("n", 0) == 0:
            included[n] = []
            continue
        if sources:
            ids = list(src["ids"])
            ks = [ids.index(s - 1) for s in sources if s - 1 in ids]
        else:
            ks = pick_sources(
                src,
                primary_image(info["normalized"], info.get("primary_image")),
                top,
            )
        cimgs = _crop_images(names, crop_images)
        for k in ks:
            data["rois"][f"{n}|{k}"] = store.roi(0, n, k)
            for image in cimgs:
                data["crops"][crop_key(n, k, image, "image", "")] = pack(
                    store.crops(0, n, k, image, "image", "average"), "image"
                )
                data["crops"][crop_key(n, k, image, "change", "average")] = pack(
                    store.crops(0, n, k, image, "change", "average"),
                    "change",
                )
        included[n] = [src["ids"][k] + 1 for k in ks]
        say(f"Path{n}: crops of {len(ks)} sources in {', '.join(cimgs)}")
    blob = json.dumps(json_safe(data), allow_nan=False).encode()
    b64 = base64.b64encode(gzip.compress(blob, 6)).decode("ascii")
    page = PAGE.read_text(encoding="utf-8")
    t = title or f"Spine sizes {pr.name}"
    page = page.replace("<title>Spine size viewer</title>", f"<title>{_esc(t)}</title>", 1)
    tag = f'<script id="spine-static" type="application/octet-stream">{b64}</script>\n<script>'
    page = page.replace("<script>", tag, 1)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    size = out.stat().st_size
    if size > MAX_BYTES:
        say(
            f"{out} is {size / 2**20:.1f} MB, over the 16 MB of an Artifact: "
            "fewer sources (--top, --sources) or crop images make it smaller"
        )
    return {"output": str(out), "bytes": size, "sources": included}


def _esc(s: str) -> str:
    """HTML-escape a title.

    Returns
    -------
    str
        s with &, < and > escaped.
    """
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def add_arguments(p: argparse.ArgumentParser) -> None:
    """``giant spine export-html``'s options."""
    p.add_argument("product", help="a spine_summary_<key>.h5 file")
    p.add_argument("--out", required=True, help="the page to write (.html)")
    p.add_argument("--paths", default=None, help="paths, e.g. 1,2 (default: all)")
    p.add_argument(
        "--sources",
        default=None,
        help="one-based source numbers to include crops of, e.g. 59,100 "
        "(default: the marked sources and the --top by q)",
    )
    p.add_argument(
        "--top",
        type=int,
        default=30,
        help="sources with the smallest q added per path (default 30)",
    )
    p.add_argument(
        "--crop-images",
        default=None,
        help="images of the crops, e.g. f0_net,f0_gain (default: the F0 images)",
    )
    p.add_argument("--marks", default=None, help="spine_marks.csv whose marks to show")
    p.add_argument("--title", default=None, help="the page's title")
    p.add_argument("--name", default=None, help="the product's name on the page")
    p.add_argument(
        "--crop-half",
        type=int,
        default=9,
        help="half-width of the crops, px (default 9)",
    )


def export_html_from_args(args: argparse.Namespace) -> int:
    """Run giant spine export-html; print a JSON report.

    Returns
    -------
    int
        The exit status, 0.
    """
    import sys

    def ints(s: str | None) -> list[int] | None:
        """Comma-separated integers.

        Returns
        -------
        list[int] or None
            The integers, or None when s is empty or None.
        """
        return [int(x) for x in s.split(",") if x.strip()] if s else None

    name, f = product_args([args.product])[0]
    rep = export_html(
        f,
        args.out,
        paths=ints(args.paths),
        sources=ints(args.sources),
        top=args.top,
        crop_images=(
            [x for x in args.crop_images.split(",") if x.strip()] if args.crop_images else None
        ),
        marks=args.marks,
        title=args.title,
        name=args.name or name,
        crop_half=args.crop_half,
        progress=lambda m: print(m, file=sys.stderr, flush=True),
    )
    print(json.dumps(rep, indent=1))
    return 0

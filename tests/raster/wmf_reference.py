"""Read MATLAB's WMF fixtures in the port's axis and coordinate conventions."""

import h5py
import numpy as np

_PARAM_NAMES = {
    "wmfPeakth": "wmf_peak_th",
    "wmfDip": "wmf_dip",
    "wmfDeblendth": "wmf_deblend_th",
    "nanThresh": "nan_thresh",
}


def _arrays(group: h5py.Group) -> dict[str, np.ndarray]:
    """Restore array axes, zero-based positions and flat per-seed vectors.

    Returns
    -------
    dict[str, np.ndarray]
        The group's arrays by name, with MATLAB axes reversed to the port's order, positions
        shifted to zero-based, and per-seed vectors flattened.
    """
    arrays = {k: d[()].T for k, d in group.items() if k != "_"}
    for key, shape in group.attrs.items():
        if key.endswith("_empty_size"):
            dims = np.asarray(shape, dtype=np.intp).ravel()
            arrays[key[: -len("_empty_size")]] = np.empty(tuple(dims))
    for key, a in arrays.items():
        if key in ("zT", "zA"):
            arrays[key] = np.moveaxis(a, -1, 0)
        elif key in (
            "seeds",
            "cand",
            "kept",
            "seeds_centroid",
            "seeds_deblend",
            "anchor",
        ):
            a[:, :2] -= 1
        elif key in ("added", "value", "nTrials", "v_deblend"):
            arrays[key] = a.ravel()
    return arrays


def load_case(
    group: h5py.Group,
) -> tuple[np.ndarray, np.ndarray, dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read one HDF5 case, returning (act_t, mask, params, out, dbg).

    Returns
    -------
    act_t : np.ndarray
        The input activity, as float64 with the last two axes swapped.
    mask : np.ndarray
        The input exclusion mask, as a boolean array.
    params : dict[str, float]
        The input parameters, by the port's names.
    out : dict[str, np.ndarray]
        The expected output arrays.
    dbg : dict[str, np.ndarray]
        The expected intermediate arrays; empty if the case has none.
    """
    inp = group["in"]
    act_t = inp["actT"][()].transpose(0, 2, 1).astype(np.float64)
    mask = inp["excludeMask"][()].T.astype(bool)
    params = {py: float(np.asarray(inp.attrs[mat]).item()) for mat, py in _PARAM_NAMES.items()}
    dbg = _arrays(group["dbg"]) if "dbg" in group else {}
    return act_t, mask, params, _arrays(group["out"]), dbg

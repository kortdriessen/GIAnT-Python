"""DMD pixels left out of a recording (``raster_exclusion.h5``).

The synthetic recording's raster is rows 8-27, columns 10-39 of the DMD;
the tests leave out its right third (columns 30-39).
"""

import json

import h5py
import numpy as np
import pytest

from giant_python.io.hdf5 import load_struct_h5
from giant_python.io.slap2_raster import (
    EXCLUSION_FILE,
    exclude_pixels,
    raster_exclusion,
    read_raster_samples,
)
from giant_python.registration import multiroi
from giant_python.registration.frames import FrameFormer
from giant_python.registration.outputs import SETTINGS_ATTR, settings_record

from .synthetic import make_layout, write_recording

SHAPE = (36, 50)


def right_third() -> np.ndarray:
    """The mask of the raster's columns 30-39."""
    mask = np.zeros(SHAPE, bool)
    mask[8:28, 30:40] = True
    return mask


def test_the_file_names_the_pixels_of_a_dmd(tmp_path):
    """A recording gets the mask of its own DMD, by its name."""
    dat = tmp_path / "rec_DMD2-TRIAL000001.dat"
    assert raster_exclusion(dat) == (None, "")
    with h5py.File(tmp_path / EXCLUSION_FILE, "w") as f:
        f["DMD2/mask"] = right_third().astype(np.uint8)
        f["DMD3/mask"] = np.zeros(SHAPE, np.uint8)
    mask, digest = raster_exclusion(dat)
    assert np.array_equal(mask, right_third()) and len(digest) == 16
    for other in ("rec_DMD1-TRIAL000001.dat", "rec_DMD3-TRIAL000001.dat"):
        assert raster_exclusion(tmp_path / other) == (None, "")
    with pytest.raises(ValueError, match="which DMD"):
        raster_exclusion(tmp_path / "rec.dat")
    # another mask has another digest
    smaller = right_third()
    smaller[8, 30] = False
    with h5py.File(tmp_path / EXCLUSION_FILE, "w") as f:
        f["DMD2/mask"] = smaller
    again = raster_exclusion(dat)
    assert np.array_equal(again[0], smaller) and again[1] != digest


def test_excluded_pixels_are_in_no_frame(tmp_path):
    """Their slots leave the layout; the other pixels' frames are the
    same to the bit."""
    layout = make_layout(tmp_path / "rec_DMD1-TRIAL000001.dat", 300, seed=5)
    write_recording(layout, seed=6)
    cut = exclude_pixels(layout, right_third(), "abc")
    assert cut.exclusion == "abc" and cut.n_excluded == 20 * 10
    assert ((cut.slot_pixel - 1) % cut.n_cols).max() == 29
    assert layout.exclusion == "" and layout.n_excluded == 0
    with pytest.raises(ValueError, match="the DMD"):
        exclude_pixels(layout, np.zeros((5, 5), bool))
    n_c = layout.num_cycles
    whole = FrameFormer(layout, read_raster_samples(layout, (0, n_c)), 0)
    part = FrameFormer(cut, read_raster_samples(cut, (0, n_c)), 0)
    assert part.pixels.size == whole.pixels.size - 200
    assert part.cols.max() == 29
    keep = np.isin(whole.pixels, part.pixels)
    for a, b in zip(whole.frames([500, 900], 2), part.frames([500, 900], 2)):
        np.testing.assert_array_equal(a.numpy()[..., keep], b.numpy())


def test_registration_never_sees_them(tmp_path, monkeypatch):
    """The window ends where the remaining pixels end, the alignment file
    says how many pixels were left out, and its settings name the mask, so
    that outputs made with all pixels are not taken for these."""
    layout = make_layout(tmp_path / "rec_DMD1-TRIAL000001.dat", 900, seed=5)
    write_recording(layout, seed=6)
    params = multiroi.MultiRoiRegistrationParams(maxshift=6)
    out = {}
    for name, lay in (
        ("all", layout),
        ("cut", exclude_pixels(layout, right_third(), "0123456789abcdef")),
    ):
        monkeypatch.setattr(
            multiroi, "raster_layout", lambda path, lay=lay: lay
        )
        multiroi.register_trial(
            layout.files[0],
            1,
            layout.total_lines - 200,
            tmp_path / f"{name}.tif",
            tmp_path / f"{name}.h5",
            params,
        )
        out[name] = load_struct_h5(tmp_path / f"{name}.h5")
        with h5py.File(tmp_path / f"{name}.h5", "r") as f:
            out[name]["settings"] = json.loads(f.attrs[SETTINGS_ATTR])
    a, b = out["all"]["slap2"], out["cut"]["slap2"]
    # one-based DMD columns 11-40, and 11-30 without the right third
    assert a["trimCols"].ravel()[[0, -1]].tolist() == [11.0, 40.0]
    assert b["trimCols"].ravel()[[0, -1]].tolist() == [11.0, 30.0]
    np.testing.assert_array_equal(a["trimRows"], b["trimRows"])
    left_out = [float(np.ravel(x["excludedPixels"])[0]) for x in (a, b)]
    assert left_out == [0.0, 200.0]
    assert a["cropCol"] == b["cropCol"] and a["cropRow"] == b["cropRow"]
    assert out["all"]["settings"] == settings_record(params)
    want = settings_record(params, "0123456789abcdef")
    assert out["cut"]["settings"] == want
    assert want["rasterExclusion"] == "0123456789abcdef"
    assert "rasterExclusion" not in settings_record(params)
    with h5py.File(tmp_path / "all.tif", "r") as f:
        wide = f["data"].shape
    with h5py.File(tmp_path / "cut.tif", "r") as f:
        narrow = f["data"].shape
        assert np.isfinite(f["data"][0]).any()
    # (frames, columns, rows) in the file: ten columns fewer
    assert narrow[1] == wide[1] - 10 and narrow[2] == wide[2]

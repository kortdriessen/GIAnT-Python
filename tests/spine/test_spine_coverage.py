"""Tests of the pixels a trial did not image (:mod:`giant_python.spine.coverage`).

The tests also cover their place in giant spine readout.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from giant_python.spine.coverage import unimaged_pixels, window_weight_kept
from giant_python.spine.pipeline import make_spine_summary
from giant_python.spine.product import read_product
from giant_python.spine.rois import masks_roiset
from giant_python.spine.summary_io import RunSummary

from . import synthetic as syn


def _stack(T: int = 6, H: int = 12, W: int = 16, level: float = 10.0) -> np.ndarray:
    """Build mean images with a NaN margin on the right (outside the scan).

    Parameters
    ----------
    T, H, W : int
        Number of trials, rows and columns.
    level : float
        Value of the pixels inside the scan.

    Returns
    -------
    np.ndarray
        (T, H, W) mean images, NaN from column 14 on.
    """
    a = np.full((T, H, W), level)
    a[:, :, 14:] = np.nan
    return a


def test_band_at_the_scan_edge_is_found() -> None:
    """A near-zero band touching the missing pixels is not imaged.

    The band is in the later trials and in every channel; one pixel around
    it is not imaged too.
    """
    ch1, ch2 = _stack(), _stack(level=1.0)
    for c, lvl in ((ch1, 0.2), (ch2, 0.02)):
        c[3:, :, 11:14] = lvl
    un = unimaged_pixels([ch1, ch2], frac=0.5, dilate=1, max_share=1.0)
    assert not un[:3].any()
    assert un[3:, :, 11:14].all()
    assert un[3:, :, 10].all() and not un[3:, :, :10].any()  # dilation
    assert not un[:, :, 14:].any()  # missing pixels are not marked
    assert not unimaged_pixels([ch1, ch2], frac=0.5, dilate=0, max_share=1.0)[3:, :, 10].any()


def test_dimming_inside_the_field_or_in_one_channel_is_kept() -> None:
    """Dark pixels away from the scan's edge are imaged.

    So are pixels that are dark in one channel only.
    """
    ch1, ch2 = _stack(), _stack(level=1.0)
    ch1[3:, 5:7, 5:7] = 0.1  # interior, both channels
    ch2[3:, 5:7, 5:7] = 0.01
    ch1[3:, :, 12:14] = 0.1  # edge band in channel 1 only
    un = unimaged_pixels([ch1, ch2], frac=0.5, dilate=1, max_share=1.0)
    assert not un.any()
    assert not unimaged_pixels([ch1, ch2], frac=0.0).any()


def test_the_frame_border_counts_as_the_edge() -> None:
    """A band at the frame's border is found without missing pixels."""
    ch = np.full((4, 8, 8), 5.0)
    ch[2:, :, 6:] = 0.0
    un = unimaged_pixels([ch], frac=0.5, dilate=0, max_share=1.0)
    assert un[2:, :, 6:].all() and un.sum() == 2 * 8 * 2


def test_unimaged_pixels_checks_its_input() -> None:
    """Channels must share a shape, and there must be one."""
    with pytest.raises(ValueError, match="shape"):
        unimaged_pixels([np.ones((2, 3, 3)), np.ones((2, 3, 4))])
    with pytest.raises(ValueError, match="at least one"):
        unimaged_pixels([])


def test_window_weight_kept() -> None:
    """The share of each window's weight on the valid pixels."""
    masks = np.zeros((2, 4, 4), bool)
    masks[0, :, :2] = True
    masks[1, :, 2:] = True
    rs = masks_roiset(masks, ["a", "b"])
    valid = np.ones((4, 4), bool)
    valid[:, 3] = False
    np.testing.assert_allclose(window_weight_kept(rs, valid), [1.0, 0.5])


@pytest.fixture
def banded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Build the synthetic session with a near-zero band in the trials' images.

    The band is at the right edge of trials 3 and 4 (as left by a step of
    online motion correction) in every per-trial image.

    Parameters
    ----------
    tmp_path : Path
        Folder to write the session under.
    monkeypatch : pytest.MonkeyPatch
        Used to put the band into the per-trial images.

    Returns
    -------
    dict
        The session's folders, as returned by syn.make_session.
    """
    s = syn.make_session(tmp_path)
    real = RunSummary.per_trial_images

    def with_band(self: RunSummary, path: int, name: str, channel: int | None) -> np.ndarray:
        """Return the run's per-trial images with the band.

        Parameters
        ----------
        self : RunSummary
            The run's summary.
        path : int
            Imaging path.
        name : str
            Name of the image.
        channel : int or None
            Channel of the image.

        Returns
        -------
        np.ndarray
            The images, with the band set to 0.02 where they have a value.
        """
        a = np.array(real(self, path, name, channel), dtype=np.float32)
        band = a[2:, :, 17:]
        a[2:, :, 17:] = np.where(np.isfinite(band), 0.02, band)
        return a

    monkeypatch.setattr(RunSummary, "per_trial_images", with_band)
    return s


def test_readout_leaves_out_the_band(banded: dict, tmp_path: Path) -> None:
    """The band is left out of every image.

    A source mostly in the band gets NaN sizes, and a source partly in it
    keeps the same window in every trial (no dip).
    """
    notes = []
    rep = make_spine_summary(
        banded["run"],
        banded["table"],
        tmp_path / "o",
        n_perm=0,
        unimaged_max_share=0.5,
        progress=notes.append,
    )
    p = read_product(rep["output"])["paths"][1]
    un = p["unimaged"]
    assert un[2:, :, 17:].any() and not un[:2].any()
    assert rep["paths"][1]["unimaged"]["3"] > 0
    assert any("were not imaged" in m for m in notes)
    for name in ("mean_ch1", "f0_silo_ch1"):
        assert np.isnan(p["images"][name][un]).all()
    assert not p["valid"][:, 16:].any()  # the band and its dilation
    kept = p["readout"]["sources"]["weight_kept"]
    assert kept[1] < 0.5 <= kept[2] < 1 and kept[0] == pytest.approx(1)
    assert rep["paths"][1]["small_windows"] == [2]
    assert np.isnan(p["readout"]["sources"]["mean_ch1"][:, 1]).all()
    norm = p["normalized"]["sources"]
    assert not norm["ok"][1] and norm["ok"][2]
    # the scene scales alike everywhere: no dip once the band is out
    np.testing.assert_allclose(norm["mean_ch1"][:, 2], 0, atol=1e-6)
    r = p["readout"]["sources"]["mean_ch1"][:, 2]
    scale = np.array([syn.trial_scale(t) for t in range(syn.N_TRIALS)])
    np.testing.assert_allclose(r / r[0], scale / scale[0], rtol=1e-5)
    assert p["image_attrs"]["mean_ch1"]["covers"] == "field"


def test_without_the_mask_the_band_makes_a_dip(banded: dict, tmp_path: Path) -> None:
    """With the mask off, the partly covered source dips in the banded trials.

    This is what the mask removes.
    """
    rep = make_spine_summary(
        banded["run"],
        banded["table"],
        tmp_path / "o",
        n_perm=0,
        unimaged_frac=0.0,
        min_window=0.0,
    )
    p = read_product(rep["output"])["paths"][1]
    assert "unimaged" not in p
    r = p["readout"]["sources"]["mean_ch1"][:, 2]
    scale = np.array([syn.trial_scale(t) for t in range(syn.N_TRIALS)])
    rel = (r / r[0]) / (scale / scale[0])
    np.testing.assert_allclose(rel[:2], 1, rtol=1e-5)
    assert rel[2:].max() < 0.99  # the footprint's edge reaches the band
    r1 = p["readout"]["sources"]["mean_ch1"][:, 1]
    assert (r1[2:] / r1[0]).max() < 0.2  # mostly in the band


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"unimaged_frac": 1.0}, "unimaged_frac"),
        ({"unimaged_frac": -0.1}, "unimaged_frac"),
        ({"unimaged_dilate": -1}, "unimaged_dilate"),
        ({"min_window": 1.5}, "min_window"),
    ],
)
def test_coverage_settings_are_checked(tmp_path: Path, kw: dict[str, float], match: str) -> None:
    """Settings that cannot work are refused before anything is read."""
    with pytest.raises(ValueError, match=match):
        make_spine_summary(tmp_path, tmp_path / "t.h5", tmp_path / "o", **kw)


def test_a_dimmer_trial_is_not_a_band() -> None:
    """A trial whose whole field is dimmer (bleaching, laser power) is not a band.

    It is not taken for a band, while a band in such a trial still is.
    """
    ch1, ch2 = _stack(), _stack(level=1.0)
    ch1[4:] *= 0.2
    ch2[4:] *= 0.2
    assert not unimaged_pixels([ch1, ch2], frac=0.5).any()
    ch1[5, :, 12:14] = 0.0
    ch2[5, :, 12:14] = 0.0
    un = unimaged_pixels([ch1, ch2], frac=0.5, dilate=0, max_share=1.0)
    assert un[5, :, 12:14].all() and un.sum() == 12 * 2


def test_missing_pixels_of_any_channel_set_the_edge() -> None:
    """The scan's edge is where any channel lacks a value.

    This holds whatever the channels' order, and no missing pixel is marked.
    """
    ch1, ch2 = _stack(), _stack(level=1.0)
    ch1[:, :, 13] = np.nan  # channel 1 misses one more column
    ch1[3:, :, 11:13] = 0.1
    ch2[3:, :, 11:13] = 0.01
    a = unimaged_pixels([ch1, ch2], frac=0.5, dilate=1, max_share=1.0)
    b = unimaged_pixels([ch2, ch1], frac=0.5, dilate=1, max_share=1.0)
    np.testing.assert_array_equal(a, b)
    assert a[3:, :, 11:13].all() and not a[:, :, 13:].any()


def test_no_source_left_is_not_a_reference() -> None:
    """When every source's sizes are NaN (all windows rejected), none is a reference.

    That is, none is in the normalization's reference set.
    """
    from giant_python.spine.pipeline import _normalize

    nan = np.full((4, 3), np.nan)
    images = {"mean_ch1": (None, {"covers": "field"})}
    norm = _normalize({"mean_ch1": nan}, images, ["mean_ch1"], np.arange(4))
    assert not norm["ok"].any()
    assert np.isnan(norm["mean_ch1"]).all()


def test_a_trial_without_values_does_not_stop_the_search() -> None:
    """A trial with no value at all (not extracted) does not empty the pixels.

    It neither empties the pixels every trial has nor gets marked.
    """
    ch1, ch2 = _stack(), _stack(level=1.0)
    ch1[1] = np.nan
    ch2[1] = np.nan
    ch1[3:, :, 11:14] = 0.2
    ch2[3:, :, 11:14] = 0.02
    un = unimaged_pixels([ch1, ch2], frac=0.5, dilate=0, max_share=1.0)
    assert un[3:, :, 11:14].all() and not un[1].any()
    assert un.sum() == 3 * 12 * 3


def test_a_wide_band_does_not_set_the_brightness_scale() -> None:
    """Without the share limit, a band covering most of the field in two trials is found.

    The rest of the field is not marked in the other trials; with the limit
    (default), such trials are skipped.
    """
    ch = np.full((6, 10, 10), 10.0)
    ch[4:, :, 4:] = 0.2  # 60% of the pixels
    un = unimaged_pixels([ch], frac=0.5, dilate=0, max_share=1.0)
    assert un[4:, :, 4:].all() and un.sum() == 2 * 10 * 6


def test_a_band_too_large_to_tell_from_the_scene_is_not_marked() -> None:
    """A brightness change together with a band over most of the field is not marked.

    It cannot be told from a change of the scene: such trials get nothing
    marked and are reported, rather than losing their windows.
    """
    ch = np.full((6, 10, 10), 2.0)
    ch[4:] = 10.0
    ch[4:, :, 4:] = 0.2
    un, skipped = unimaged_pixels([ch], frac=0.5, dilate=0, with_skipped=True)
    assert not un.any()
    assert skipped.size > 0
    # a narrow band in the same situation is still found
    ch = np.full((6, 10, 10), 2.0)
    ch[4:] = 10.0
    ch[4:, :, 9:] = 0.2
    un, skipped = unimaged_pixels([ch], frac=0.5, dilate=0, with_skipped=True)
    assert un[4:, :, 9:].all() and un.sum() == 2 * 10 and skipped.size == 0


def test_wide_band_skipped_by_default() -> None:
    """With the default share limit, a band over 60% of the field is reported.

    It is reported, not marked.
    """
    ch = np.full((6, 10, 10), 10.0)
    ch[4:, :, 4:] = 0.2
    un, skipped = unimaged_pixels([ch], frac=0.5, with_skipped=True)
    assert not un.any()
    np.testing.assert_array_equal(skipped, [4, 5])


def test_nanpercentile_over_trials_is_numpys() -> None:
    """The sorted-stack percentile equals np.nanpercentile to the bit.

    This holds for pixels with few, one or no values and with infinite values.
    """
    from giant_python.spine.coverage import nanpercentile_over_trials

    rng = np.random.default_rng(0)
    for trials in (1, 2, 3, 6, 17):
        a = rng.gamma(2.0, 3.0, (trials, 20, 30))
        a[rng.random(a.shape) < 0.2] = np.nan
        a[:, 0, :5] = np.nan  # no value
        a[: trials - 1, 1, :5] = np.nan  # one value
        a[0, 2, 0] = np.inf
        for q in (75, 50, 10, 0, 100):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                expect = np.nanpercentile(a, q, axis=0)
            np.testing.assert_array_equal(nanpercentile_over_trials(a, q), expect)
    assert np.isnan(nanpercentile_over_trials(np.zeros((0, 2, 2)), 75)).all()
    # a percentile outside 0 to 100 is refused, as by numpy
    for q in (101, -1, np.nan):
        with pytest.raises(ValueError, match="range"):
            np.nanpercentile(np.ones((2, 1)), q, axis=0)
        with pytest.raises(ValueError, match="range"):
            nanpercentile_over_trials(np.ones((2, 1)), q)
    # an infinite neighbour gives NaN in numpy (inf - inf in its
    # interpolation), also at the exact ends; so it does here
    for values, q in (([1, np.inf], 100), ([np.inf], 50), ([-np.inf, 1], 0)):
        a = np.array(values, float)[:, None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            expect = np.nanpercentile(a, q, axis=0)
        assert np.isnan(expect).all()
        np.testing.assert_array_equal(nanpercentile_over_trials(a, q), expect)

"""Native TIFF array reading without acquisition-specific transformations."""

from pathlib import Path

import numpy as np


def read_tiff(path: str | Path) -> np.ndarray:
    """Read a TIFF eagerly, preserving native dtype, rank and page ordering.

    Reference intensity scaling, channel reshaping and PSF cropping are
    caller policies, not generic TIFF decoding. Import tifffile only on use.

    Returns
    -------
    np.ndarray
        The TIFF pages as read by tifffile.imread, with native dtype.
    """
    import tifffile

    return tifffile.imread(path)

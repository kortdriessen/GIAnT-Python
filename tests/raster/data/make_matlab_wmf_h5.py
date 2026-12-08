"""Pack four complete MATLAB WMF inputs and their reference outputs losslessly.

Usage: python make_matlab_wmf_h5.py matlab_wmf_full.h5 matlab_wmf.h5

Run make_matlab_wmf.m to produce the full file. Its real-crop case requires
fixtures/real_crop_input.h5 beside the MATLAB script. The same actT and
excludeMask datasets are also preserved in the compact file's real_crop/in
group. Both files use the original MATLAB HDF5 axis order and coordinates.
"""

import sys

import h5py

CASES = ("fallback_kernel", "islands_nan", "three_trials", "real_crop")


def main(src: str, dst: str) -> None:
    """Keep each case's inputs, final seed results and selected images."""
    with h5py.File(src, "r") as full, h5py.File(dst, "w") as small:
        small.attrs["source"] = "make_matlab_wmf.m (GIAnT-MATLAB e61873b)"
        for name in CASES:
            for section in ("in", "out"):
                source = full[name][section]
                target = small.create_group(f"{name}/{section}")
                target.attrs.update(source.attrs)
                for field, dataset in source.items():
                    if field in ("Z", "F") and name not in (
                        "islands_nan",
                        "real_crop",
                    ):
                        continue
                    a = dataset[()]
                    if a.nbytes > 2000:
                        target.create_dataset(
                            field,
                            data=a,
                            chunks=a.shape,
                            compression="gzip",
                            compression_opts=9,
                            shuffle=(field == "actT"),
                        )
                    else:
                        target[field] = a


if __name__ == "__main__":
    main(*sys.argv[1:])

# GIAnT-Python

![Version](https://img.shields.io/badge/version-0.1.14-black)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
![Interrogate](https://img.shields.io/badge/interrogate-100.0%25-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-100%25-brightgreen)
[![License](https://img.shields.io/badge/license-MIT-brightgreen)](LICENSE)
![Python](https://img.shields.io/badge/python->=3.10-blue?logo=python)
![support](https://img.shields.io/badge/support-supported-brightgreen) 

GIAnT-Python is a Python package for processing glutamate imaging data, with advanced capabilities for SLAP2 recordings.

Currently implemented: **SLAP2 raster registration** (a port of GIAnT-MATLAB's MultiRoiRegistration, on the CPU or a CUDA GPU), **SILo source extraction for SLAP2 raster (multi-ROI) recordings** (a port of GIAnT-MATLAB's SILo, on one machine or as stages to scatter), and **SLAP2 Band Scan processing**: **BandSILo source extraction and Band Scan ROI annotation** from pre-registered recordings. Additional functionality is available in [GIAnT-MATLAB](https://github.com/AllenNeuralDynamics/GIAnT-MATLAB), and efforts are underway to port it into GIAnT-Python.

The methods are described in two bioRxiv preprints. [GIAnT: a Glutamate Imaging Analysis Toolbox](https://doi.org/10.64898/2026.08.07.743580) (Xie et al., 2026) presents motion correction and source extraction for glutamate imaging and their validation against simulations and expansion microscopy. [Measuring neuronal input-output operations in vivo with random access projection microscopy](https://doi.org/10.64898/2026.11.05.764682) (Xie et al., 2026) presents the SLAP2 microscope, whose raster (multi-ROI) and Band Scan recordings this package processes. Full references are under [Citation](#citation).

The current F0 network is `iGluSnFR4f_80Hz_v3` for iGluSnFR4f recordings (`slap2-f0 checkpoint iGluSnFR4f_80Hz_v3`; released 2027-01-01) and `iGluSnFR4s_80Hz_v1` for iGluSnFR4s recordings (released 2026-12-30); a network is named after the indicator and frame rate it was trained for. New in this release: like `s8_ft` before it, it reads each trial's registration summary statistics (`*_REGSTATS-80Hz.h5`) and sub-pixel alignment blur, and it also reads the statistics files of the recording's other trials, as `iGluSnFR4s_80Hz_v1` does. Activity that many synapses share (cortical slow waves, strong responses to stimuli) stays in the traces with it; `iGluSnFR4f_80Hz_v2` took much of it into F0. `iGluSnFR4f_80Hz_v3` uses the images of the reference stack that registration saves with its estimate of depth (`iGluSnFR4f_80Hz_v2`, `iGluSnFR4f_80Hz_v1`, `s8_ft`, `s7_ft` and `s6_ft` remain available by name). `giant silo --f0-ckpt` now passes `--sd` and `--fast` automatically (~3x faster streaming prediction). When `*_BASELINE-80Hz.h5` includes `/sd`, localization uses pooling-deattenuated network uncertainty (`localization_sd=True`; the same scaling of the solver's variance, `solver_sd`, is off by default because with the present event penalty it drops real events on bright structures), alongside pooling-conserved 200 Hz kernel variance (`variance_mode='kernel'`), correlation-aware projected SNR (`snr_mode='projected'`), and peak-preserving clamped bicubic across-trial resampling (`warp_interp='cubic_clamped'`; see [Variance factors, spatial pooling, and sub-pixel interpolation](docs/source/variance_and_interpolation.rst)). The release also adds browser ROI drawing on raster sessions (`giant annotate-raster`), WMF seeding (`peak_method='wmf'`), multi-GPU-worker registration (`--gpu-workers`), whole-trial multi-process preparation and solving (`--prepare-workers`, `--trial-workers`), sparse-movie tiled localization, and parallel spine and patchwise alignment steps. For what changed relative to GIAnT-MATLAB, how the results compare, what changed since v0.1.13 and v0.1.12, and what is still open, see the [release notes](#release-notes-slap2-source-extraction-in-python-november-2026).

## Requirements and scope

GIAnT-Python processes SLAP2 recordings. It reads a session folder as the SLAP2 acquisition software wrote it:

- **Raw recordings:** the `.dat` files, one per trial and imaging path (`<acquisition>_DMD<path>-TRIAL<number>.dat`). A continuous recording is split into several files whose names end in `-CYCLE-<number>`, in place of or after the trial number.
- **Sidecars:** the `.meta` files that SLAP2 writes beside the `.dat` files. There is one per acquisition and imaging path (`<acquisition>_DMD<path>.meta`), shared by all trials of that acquisition. It is a MATLAB v7.3 (HDF5) file holding the acquisition's settings: the ROIs and DMD patterns, the plan that says which pixels each scanned line samples, the line period, the channels saved, and the clock reference from which trial times are computed. A `.dat` file cannot be decoded without its `.meta` file, and the reader looks for it under the `.dat` file's name without the `-TRIAL` and `-CYCLE` suffixes, so the two must stay in one folder under their original names.
- **Reference stacks:** the `*-REFERENCE*.tif` files of each imaging path, anywhere below the session folder (usually in a `refStack` subfolder). The trial table stores them, and Band Scan processing reads them.

  *Note (December 2026).* The SLAP2 acquisition software has a new reference stack builder (`slap2.util.computeReferenceImage` in the vidriotech/slap2 repository, merged on 11 December 2026). It estimates the motion of every scanned line in 3D, unwarps rolling-shutter shear, keeps adjacent planes continuous in Z and leaves sheared or Z-jumped frames out of the average, where the earlier builder averaged frames after integer shifts. Recalculating the reference stacks of earlier sessions with it, from their raw stack recordings, will improve reference quality. The legacy stacks of 885233_2026-10-02, for example, correlate with the recorded trial-mean images at only 0.44 (path 1) and 0.88 (path 2), and path 2's stack matches the data about as well at a second depth 7 µm away from the first, consistent with a Z discontinuity in the stack. In GIAnT-Python the stacks are used by Band Scan processing (raster registration builds its template from the trial's frames), and a reference-based estimate of focal shifts would depend on them. To rebuild a session's stacks:

  - Move the legacy `-REFERENCE` files outside the session folder first, and note their names. Stacks are found by a recursive search below it, so a second matching file in a subfolder makes the trial table fail ("Too many CONFIG1 reference stacks found") or lets Band Scan processing read the old stack. The trial table takes each path's `CONFIG1` stack and falls back to any `*DMD<n>*-REFERENCE*` file; Band Scan processing takes the `CONFIG2` stack and falls back only to `*DMD<n>-REFERENCE*`, a name without a configuration.
  - `computeReferenceImage` returns the stack without saving it. To write the file GIAnT reads, run `slap2.util.ReferenceStackBuilder.runPythonGpu(rawStackTif, 'OutTif', fullfile(sessionDir, legacyName))` on the raw stack recording of every imaging path, where `legacyName` is the name of the legacy stack it replaces (with its `DMD<n>` and `CONFIG<k>`), so that the new stack is found where the old one was. It runs in MATLAB with the slap2 package on the path and a Python with PyTorch (`SLAP2_REFSTACK_PYTHON`). Rebuild every configuration a path had, each under its own legacy name: without its `CONFIG1` stack the trial table takes another configuration's without warning, and without its `CONFIG2` stack Band Scan processing has none. Since 15 December the builder takes a path's further configurations and co-registers them with the first: `'AuxRawTifs', {rawConfig2Tif}, 'AuxOutRefTifs', {fullfile(sessionDir, legacyConfig2Name)}`, each output in the position of its raw stack.
  - A processed session does not pick up rebuilt stacks by itself: the trial table stores the stacks' metadata, and Band Scan processing reuses the lookup table cached in `motion_correction/bandRegLookupTable.h5`. Build a new trial table with a new results folder (`giant trial-table path/to/session --save-dir path/to/new_output`) and process the session from it.

Each session also needs a **trial table** (`trial_table.h5`), the file that organizes its recordings. It lists every `.dat` file with its epoch, trial and imaging path, the lines to read from it, the reference stacks, the trial times, and the folders for inputs (`datadr`) and results (`savedr`). For SLAP2 sessions GIAnT-Python builds the trial table (below), as GIAnT-MATLAB's `buildTrialTableSLAP2` does; trial tables for other microscopes (GIAnT-MATLAB's `buildTrialTable`) cannot be built in Python. Recording files are never renamed, moved or regrouped, and the analysis trials are those of the table: later steps do not split or merge them.

The steps after the trial table depend on the scan mode:

- **Raster (multi-ROI) recordings** are registered and source-extracted in Python (below) and need no further inputs.
- **Band Scan recordings** are registered with GIAnT-MATLAB's `BandRegistration`, which is not ported. BandSILo then needs its outputs: each trial's alignment file (`*_ALIGNMENTDATA.h5`) and the band registration lookup table (`bandRegLookupTable.h5`).

Not supported: SILo for recordings other than SLAP2 raster, standalone deconvolution, trial tables for other microscopes, and config-file loading.

## Installation

If you choose to clone the repository, you can install the package by running the following command from the root directory of the repository:

```bash
uv sync
```

## Development
Please test your changes using linting and testing:
```bash
uv run interrogate --verbose # Checks docstring coverage
uv run ruff check # Runs format checks
uv run pytest # Check tests and test coverage 
```

## Build SLAP2 trial tables

`build_trial_table_slap2` writes a SLAP2 session's `trial_table.h5` as GIAnT-MATLAB's `buildTrialTableSLAP2(dr, savedr, true)` does: every `.dat` file of the folder in one epoch, triggered recordings lined up across the two paths (including the Feb 2024 trial-numbering bug), continuous (`-CYCLE-`) recordings cut into trials of at most 200000 lines, reference stacks found below the folder, and trial times from the FPGA line clock in the `.meta` file (else from file times). MATLAB and Python registration and SILo read it unchanged.

```python
from giant_python.pipeline import build_trial_table_slap2

build_trial_table_slap2("path/to/session", save_dir="path/to/output", max_duration_s=180)
```

or `giant trial-table path/to/session --save-dir path/to/output --max-duration-s 180`. `max_duration_s` keeps only the first seconds of the session, as the integration-test capsule's `trimTrialTableSLAP2` does; the whole table is then also written as `trial_table_untrimmed.h5`.

## Register raster recordings

`register_multiroi` registers every trial and DMD path of a MATLAB-written trial table, as GIAnT-MATLAB's `MultiRoiRegistration` does, and writes the same files: `E<epoch>T<trial>DMD<path>_REGISTERED_DOWNSAMPLED-80Hz.h5` (or `.tif`) and `..._ALIGNMENTDATA.h5` under `<savedr>/motion_correction`. It then rewrites the table's `motion_correction` group in MATLAB's layout, so GIAnT-MATLAB SILo can use the results unchanged.

```python
from giant_python import ExecutionOptions, register_multiroi

register_multiroi(
    "path/to/trial_table.h5",
    {"align_hz": 80},  # MultiRoiRegistrationParams fields
    execution=ExecutionOptions(device="auto", max_workers=6, verbose=True),
)
```

or `giant register path/to/trial_table.h5 --device cuda`. On the CPU, trials run in `max_workers` parallel processes; on a GPU, one at a time unless `--gpu-workers N` is given (N processes sharing the GPU's memory in equal parts). Processes that share a GPU take turns on it, so several workers gain little by themselves (6 were 1.7 times as fast as 1 on a 48 GB card). `giant register` therefore starts NVIDIA's Multi-Process Service for the run where it can (`--mps auto`, the default; `--mps on` requires it, `--mps off` never starts it): its daemon listens in a temporary folder of its own, serves only this run's workers and ends with the run, and the workers' calls then run side by side. If MPS startup fails in `--mps auto`, registration continues and logs the reason at INFO (shown with `--verbose`) on non-Linux systems, when the control program is missing or when several CUDA devices are visible (`CUDA_VISIBLE_DEVICES` chooses one), or at WARNING if the installed service fails to start or serve the GPU. The results are the same either way; on the same card 24 trial-paths took 40 s with 4 workers taking turns and 17 s with 8 workers through the service. The command lists trials flagged `registrationFailed` and exits with status 1 if the registration of any trial raised (those trials get no outputs and empty filenames). Cells of a ragged trial table without a recording are skipped: their filenames stay empty and they are flagged `registration_failed`.

- By default frames are registered sequentially, in MATLAB's order, so results match GIAnT-MATLAB within single-precision rounding. `schedule="grow"` instead matches frames in batches, growing outward from seed frames spread over the trial (see `giant_python.registration.growth`); it is experimental and gives slightly different motion.
- By default (`compensate_online=True`, since 2026-12-04) registration undoes the online motion correction line by line, as MATLAB's `compensateOnline` does; the alignment file then records each frame's reference offset (`slap2/onlineCompensation`). `--no-compensate-online` (`compensate_online=False`) is GIAnT-MATLAB's default, for comparisons with it. Trials registered earlier without compensation are registered again when `giant register` runs with the new default (existing outputs are kept only when their settings match).
- Samples that the online correction moved behind the DMD curtain get no weight, in registration and in SILo's raw frames. The acquisition blanks the mirrors outside the acquisition path's `dmdCurtain` (metadata), and the online x offset can move superpixels at the end of an ROI there; they are still sampled but get no light. A pixel with only such samples in a frame is NaN instead of near 0. See `giant_python.io.slap2_raster` and [GIAnT-Python#66](https://github.com/AllenNeuralDynamics/GIAnT-Python/issues/66).
- `varFacDS` is stored deflate-compressed (`var_factor_deflate=1`, about 16x smaller, identical values; MATLAB's `h5read` decompresses transparently). Set it to 0 for MATLAB's uncompressed layout. Registered movies are deflated HDF5 by default (`movie_deflate=1`, about 7x smaller than TIFF), which MATLAB SILo also reads. `save_tif=True` (`--tif`) writes MATLAB's default BigTIFF instead. Registering a trial again in the other format leaves its earlier movie in the folder; SILo, the viewer, `giant focus-stats`, `giant stack-depth` and the calibration then read the movie in the format that the alignment file records, or the newer one if it records none (GIAnT-MATLAB's).
- Each trial also gets `<stem>_REGSTATS-80Hz.h5`: per-pixel summary statistics for the F0 network (slow and fast variance, fast skewness, shared modes, share of zeros), each with its photon-noise expectation from the trial's raw samples (`--no-stats` skips them). `giant reg-stats path/to/trial_table.h5` computes them for trials registered earlier, GIAnT-MATLAB's included. See [Registration summary statistics](docs/source/reg_stats.rst).
- The alignment file also holds each frame's gain and loss of in-focus structure per channel (`focusGain`, `focusLoss`), by which SILo discards frames for focal shifts (since 17 December 2026). `giant focus-stats path/to/motion_correction` saves them beside trials registered earlier, GIAnT-MATLAB's included (`<stem>_FOCUS-80Hz.h5`).
- If the trial table has a reference stack, registration also estimates each frame's depth in it, in micrometers (`stackDepth` in the alignment file; `--no-stack-depth` skips it). Frames are still matched in the image plane against the trial's own frames only; the depth is estimated afterwards and changes neither the movie nor the motion. `giant stack-depth path/to/trial_table.h5` estimates it for trials registered earlier, GIAnT-MATLAB's included (`<stem>_STACKDEPTH-80Hz.h5`), and `giant register` does so for the trials whose outputs it keeps. See [Depth in the reference stack](docs/source/stack_depth.rst).
- Not yet ported: `refStackTemplate`, `isReVolt` and integration ROIs. Setting any of them raises `NotImplementedError`.
- Only single-plane recordings with one or two channels are supported.

## Run BandSILo

Use the actual trial-table filename, or pass a loaded `TrialTable`:

```python
from giant_python import ExecutionOptions, extract_band_sources

summary = extract_band_sources(
    "path/to/trial_table.h5",
    execution=ExecutionOptions(max_workers=6, verbose=True),
)
```

Annotations are disabled by default. Use `BandSiloParams` for scientific settings, `ExecutionOptions` for workers/progress/trial limits, and `AnnotationOptions` for ROI inclusion and GUI policy. A chainable `Pipeline` is also available; see [API and data conventions](docs/source/migration.rst).

**Paths matter:** raw inputs come from the table's `datadr`; results are written under its `savedr`, in `source_extraction/experiment_summary.h5`. Copying the table does not change either directory. For explicit directory overrides and a fresh output location, use [the staging example](examples/extract_band.py).

### Manual ROIs

- Draw or load annotations with `annotate_rois(table_or_filename)` or `Pipeline.annotate()`.
- Extract using existing ROIs with `annotations=AnnotationOptions(enabled=True, interactive=False)`. Missing required annotations raise an error.
- The CLI provides `giant annotate` and `giant extract`, each taking a trial-table filename. For extraction with existing ROIs and no GUI, select `--draw-user-rois --headless`.

Annotations are stored beneath the table's `savedr` in `annotations/annotations.h5`.

## Run SILo on raster recordings

`giant silo` extracts sources from registered SLAP2 multi-ROI (raster) recordings as GIAnT-MATLAB's `SILo.m` does, and writes the same files in MATLAB's schema: `source_extraction/experiment_summary.h5`, `source_extraction/per_trial_summary.h5` and the trial table's `source_extraction` fields. MATLAB's algorithm is the default (moving-median localization, fitted baseline, the kinetics test), except that the trials are aligned with patchwise displacement fields instead of MATLAB's default rigid shifts (`--alignment rigid`), the fits run to convergence instead of stopping at MATLAB's iteration caps, by default the footprint fit holds its variance at its start (the solver's default, `footprint_variance='fixed'`; `--set footprint_variance=model` gives MATLAB's loss), by default the seeding is faster and does not seed one source twice (below), and footprints may spread over 5 x 5 pixels around their source instead of MATLAB's 3 x 3 (`--valid-kernel 3` is MATLAB's).

```bash
giant register path/to/trial_table.h5
giant silo path/to/trial_table.h5 --verbose
```

or `run_silo(table, SiloParams(), SiloExecution(...))` from `giant_python.pipeline.silo` (in a script, under `if __name__ == "__main__":`: the worker processes are spawned and import it). Per path, trials are localized in parallel (`--workers`), the path is planned, and each trial is loaded at the selected pixels while the previous trial's subproblems are solved (`--solver-workers` processes of `--solver-threads` threads). `SiloParams` (in `giant_python.models.params`) is the one parameter set of all stages, with MATLAB's SLAP2 defaults; set fields with `--set name=value` or `--params file.json`. Existing annotations (`annotations/annotations.h5`: soma masks and user ROIs) are read; ROIs are not drawn. Without that file, an `ANNOTATIONS.mat` of earlier SILo versions in `savedr`, the table's folder or `datadr` is imported: each path's ROIs are placed in this registration by matching the mean image of the old registered movie they were drawn on (beside the file) to this registration's, and saved as `annotations/annotations.h5` (`--legacy-annotations ignore` skips it; ROIs that cannot be placed stop the run). If the raw files' acquisition record (`*.annotation.json`, written by the SLAP2 software) lists soma planes but the annotations hold no soma ROI, the run stops instead of seeding sources on the soma (`--allow-missing-soma-rois` runs anyway).

The stages also run on their own, for any subset of their units, with file contracts between them, so that a pipeline can scatter them over machines: `giant silo-localize`, `silo-plan`, `silo-prepare` (one container per trial-path), `silo-dispatch --machines N` (job files of about equal work), `silo-solve JOB` (needs only the job file and its containers) and `silo-collect`. Every output records a settings hash; units whose outputs exist with the same settings are skipped. Results do not depend on how the work is split. On a single many-core workstation, `giant silo --prepare-workers N --trial-workers M` (or the same options on `silo-prepare` and `silo-solve`) prepares N trials and solves M trials at once in processes of their own, which is several times faster than the streamed run and gives the same files. See [SILo for SLAP2 raster recordings](docs/source/silo.rst).

With the F0 network's baselines (slap2-F0-network) the run localizes and extracts with them instead of the moving median and the fitted baseline: `giant silo TABLE --baseline-dir DIR` (baselines made beforehand), or `--f0-ckpt PATH` to predict the missing ones with `slap2-f0 predict-registered` (on the GPU; GIAnT-Python calls its command line and does not import it). This sets `baseline_source='network'`: automatic physical single-photon pulse-gain scaling (`photon_scale='auto'`, measuring $g_2 = \mathbb{E}[A^2]/\mathbb{E}[A]$ per trial from `*_REGSTATS-80Hz.h5` or raw second differences; `--photon-scale 25` restores MATLAB's fixed 25-count scale), no surround and the bootstrap null in localization, the network's baseline times one regularized gain per pixel in the solver (`baseline_mode='gain'`, `gain_prior_sd=0.25`), the unified affine noise-law variance denominator (`variance_model='law'`), the per-frame calibrated event penalty (`lam_z=1.5`, `lam_level='law'`, `lam_per_frame=True`, Campbell skewness `lam_skew='campbell'`, leave-one-out quiet centering `lam_center='quiet'`, and footprint/rate correlation `lam_corr_mode='footprint'`), sub-pixel `G @ hs` footprint initialization (`consistent_init=True`), gap-masked WLS least-squares traces (`ls_mode='wls'`), and seeding where the recorded events exceed their local background (`peak_method='local_background'`, with one setting, `--set seed_min_rate=2` events per minute; `--set peak_method=precision_map` gives the default until 2026-12-24). Each can still be set: `--photon-scale 25 --set lam_z=0 --set variance_model=legacy` gives the fixed penalty `lam` on MATLAB's 25-count scale. The summary records the baseline files and the checkpoint. See [SILo for SLAP2 raster recordings](docs/source/silo.rst).

The trained networks are public: the current one for iGluSnFR4f, `iGluSnFR4f_80Hz_v3` ([release `iGluSnFR4f_80Hz_v3`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v3)), the one for iGluSnFR4s, `iGluSnFR4s_80Hz_v1` ([release `iGluSnFR4s_80Hz_v1`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4s_80Hz_v1)), and the earlier `iGluSnFR4f_80Hz_v2` ([release `iGluSnFR4f_80Hz_v2`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v2)), `iGluSnFR4f_80Hz_v1` ([release `iGluSnFR4f_80Hz_v1`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v1)), `s8_ft` ([release `s8_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s8_ft)), `s7_ft` and `s6_ft` ([release `s7_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s7_ft)) are assets of slap2-F0-network. `slap2-f0 checkpoint iGluSnFR4f_80Hz_v3` downloads the file once, checks its SHA-256 and prints its path, so `giant silo TABLE --f0-ckpt "$(slap2-f0 checkpoint iGluSnFR4f_80Hz_v3)"` runs with the current network; for an iGluSnFR4s recording, give `iGluSnFR4s_80Hz_v1` in both places (`iGluSnFR4f_80Hz_v3` needs a slap2-f0 of 2027-01-01 or later, `iGluSnFR4s_80Hz_v1` one of 2026-12-30; `iGluSnFR4f_80Hz_v3`, `iGluSnFR4f_80Hz_v2`, `iGluSnFR4s_80Hz_v1`, `iGluSnFR4f_80Hz_v1` and `s8_ft` read `<stem>_REGSTATS-80Hz.h5`, written by `giant register` or `giant reg-stats`; `iGluSnFR4f_80Hz_v3`, `iGluSnFR4f_80Hz_v2` and `iGluSnFR4s_80Hz_v1` also read those of the other trials of the same epoch and path, so keep them all beside the registered movies; `iGluSnFR4f_80Hz_v3` needs at least four others to tell shared activity that lasts for seconds from light, and follows changes of depth only where the alignment file holds the stack's images (`stackDepth/planes`, registration with a reference stack since 2027-01-01); use `s7_ft` for iGluSnFR4f movies without registration statistics). `--f0-ckpt` now passes `--fast` and `--sd` to `predict-registered` automatically (~3x faster streaming prediction, with `/sd` saved for localization and extraction). You can still predict beforehand with `slap2-f0 predict-registered MOCO_DIR --ckpt iGluSnFR4f_80Hz_v3 --out DIR --sd --fast --prefetch 2` (with `--channel` set to the run's activity channel) and pass `giant silo TABLE --baseline-dir DIR`.

The indicator's decay (`tau_s`, which sets the solver's temporal kernel, the localization filter, the kinetics test and the F0 export's activity mask) follows the recording's green-channel indicator in its `acquisition.json`: iGluSnFR4f 24 ms (the default; such runs are unchanged), iGluSnFR4s 153 ms. The run prints the indicator and decay it used and saves the decay in the summary's params. Without `acquisition.json`, or for an indicator the table (`giant_python.calibration.indicators`) does not list, it runs at 24 ms with a warning. `--set tau_s=VALUE` always wins; channel 2's `tau2_s` (0.15 s) does not change, and with `--activity-channel 2` the green indicator is not used (`tau_s` stays 0.024 s unless set). The iGluSnFR4f networks (`iGluSnFR4f_80Hz_v3`, `iGluSnFR4f_80Hz_v2`, `iGluSnFR4f_80Hz_v1`, `s8_ft`, `s7_ft`, `s6_ft`) have an 8-frame blind window on each side at 80 Hz: events of a slower indicator outlast it and leak into the baseline. iGluSnFR4s has its own network, `iGluSnFR4s_80Hz_v1`, with 46 frames on each side (slap2-F0-network#32). `giant silo` therefore warns, prominently but without stopping, when a baseline file (`f0_indicator` attribute) or the `--f0-ckpt` checkpoint (`indicator` entry) was made for another indicator than the recording's; files and checkpoints without that record count as iGluSnFR4f. See "The indicator's decay" in [SILo for SLAP2 raster recordings](docs/source/silo.rst).

To draw soma ROIs for a raster session, `giant annotate-raster [TRIAL_TABLE]` serves a local page (http://127.0.0.1:8791) and writes `<savedr>/annotations/annotations.h5`, the file `giant silo` reads (GIAnT-MATLAB's layout). It needs only the registration: ROIs are drawn on the mean image of the whole session, of a range of trials or of one trial. The page also shows per-trial statistics (brightness, match to the session, sharpness, motion) and points out the trials that look unusual.

To inspect runs by eye, `giant view RUN [RUN ...]` serves a local page (http://127.0.0.1:8766): the activity images with the runs' sources overlaid (two runs compared source by source), and, trial by trial, the aligned 80 Hz movie, the fitted activity rendered into it and the residual movie - activity (with `--baseline-dir`, also the network's baseline). See "Viewing a run" in [SILo for SLAP2 raster recordings](docs/source/silo.rst).

`giant export-f0 RUN OUT` writes training data for the F0 network from a run: per trial and path, the registered movie and the fitted activity on the same grid (the training target is movie - activity), with QC values, in the layout slap2-F0-network's reader takes. It replaces slap2-F0-network's MATLAB exporter for GIAnT-Python runs, renders the 200 Hz traces into the 80 Hz frames without smoothing them twice (`--kernel exact`) and moves the footprints through SILo's own across-trial maps. `giant export-f0-layout TABLE` writes each registered trial's raster layout, frame times, motion and single-photon pulse statistics, from which slap2-F0-network's simulator forms frames as the recording's were formed. See [Training data for the F0 network](docs/source/f0_export.rst).

Every run also annotates spots of several sources (sources within 2.5 px) in `experiment_summary.h5`: `merge` (one source cut in two), `continuum` (one object whose events occur at varying positions), `close_pair` (separate sources), `undecided`; the sources and traces are unchanged, so an analysis can merge a spot's sources afterwards. `giant silo-spots TABLE` annotates an existing summary. See [Spots of several sources](docs/source/silo.rst).

Two seeding settings are not MATLAB's and are on by default: `seed_fit='local'` runs the Gaussian seed fits locally and to convergence, which takes seconds per path instead of minutes; `seed_merge_px=1.5` rejects a residual peak that ends within 1.5 pixels of another one, so a source that falls between pixels is not seeded two or three times. `--set seed_fit=matlab --set seed_merge_px=0` gives MATLAB's Gaussian seeding.

`--set peak_method=wmf` selects MATLAB's whitened matched-filter seeding from aligned trials. Its peak, dip and residual thresholds are `wmf_peak_th=3`, `wmf_dip=3` and `wmf_deblend_th=8`. A path with fewer than four imaged valid trials uses Gaussian seeding. The optional evidence test judges every source when WMF is selected.

## Raster SILo localization (multi-ROI)

The per-trial localization of SILo (`loadAndProcessTrialAsync`, `localizeSources_vIM` and `getActImPeaks`) can also be used on its own. It reads GIAnT-MATLAB's registered 80 Hz movies and returns each trial's activity image, the summary image that is seeded, and the seeds:

```python
from giant_python.extraction.raster.localization import RasterLocalizationParams
from giant_python.extraction.raster.trial import localize_trial

loc, trial = localize_trial(
    "path/to/motion_correction",
    "E1T1DMD1_REGISTERED_DOWNSAMPLED-80Hz.tif",
    num_channels=2,
    baseline_dir="path/to/baselines",  # optional: slap2-f0 predict-registered
)
loc.peaks  # [amplitude, row, col, sigma], 0-based
```

With the defaults the activity image agrees with MATLAB to float32 rounding, and seeds agree at the default threshold. Three detection options, all off by default, are meant for an unbiased baseline such as the F0 network's (`baseline_dir`):
- `surround=False`: no difference-of-Gaussians surround in the spatial filter.
- `null="bootstrap"`: each trial's activity image is calibrated per pixel brightness against noise movies with the trial's baseline, gain, noise correlations and skew. `variance_floor=False` drops the `Vb` floor of the Z-score with it.
- `score="soft_threshold"`: at each local maximum, `max(0, u - soft_th)^2` replaces the squared value.

## Results and cautions

BandSILo returns an `ExperimentSummary`, which is also saved to disk (its fields are described under [Output: the experiment summary](#output-the-experiment-summary)). `ExperimentSummary.from_h5(path)` reads the file back, and it reads raster SILo's summaries too (see [Reading the file](#reading-the-file)). Access imaging paths through `summary.paths`; each path contains sources, ROIs, visualizations, frame information, depths, and global fluorescence. Arrays are eager and may share storage. `path_index` is zero-based; disk groups start at `Path1`.

- Extraction saves least-squares `dF_ls`, convolution-constrained `dF_denoised`, and fitted `events`. Source activity uses channel zero; other channels and missing observations are NaN. Events are not automatically neuronal spikes, and smoother traces do not establish improved SNR.
- ROI `Fsvd` is written as NaN unless supplied explicitly; BandSILo does not compute it. Disabled or empty annotations produce zero-ROI datasets.
- Acquisition line indices are one-based; spatial coordinates are zero-based `[z, y, x]`. Saved offline shifts follow the MATLAB SILo alignment-displacement sign.
- **Use a fresh output location for each analysis.** Updating an existing summary preserves unrelated paths and existing root parameters/layout flags; writes are not atomic replacement or resume.

## Output: the experiment summary

Source extraction writes its results to `source_extraction/experiment_summary.h5` under the trial table's `savedr`. BandSILo and raster SILo write the same groups, in GIAnT-MATLAB's schema; a field that only one of them writes is marked *band* or *raster* below. Raster SILo also writes `per_trial_summary.h5` beside it, with the quantities that differ between trials.

### Reading the file

- `giant_python.io.load_struct_h5(path)` returns the file's groups as nested dictionaries. Numeric datasets come back as NumPy arrays in the dimension order listed below, whichever program wrote the file. String datasets are decoded: an array of strings for several entries, a plain `str` for a single one (for example `user_rois/labels` with one ROI). The loader does not return the flag `/row_major` or HDF5 attributes (the spot label names and settings, the baseline records, `annotation_enabled`); `ExperimentSummary.from_h5` returns them, or read them with `h5py`.
- `ExperimentSummary.from_h5(path)` reads either program's file into an `ExperimentSummary` object, with the arrays in the dimension order listed below.
  - From a BandSILo file it returns what BandSILo returned (see [Results and cautions](#results-and-cautions)).
  - From a raster SILo file it returns the same model, plus the fields that only raster SILo writes, as optional attributes:
    - on each source, `kinetic_score`, `kinetic_n_events` and `spot_id`;
    - on each path, `rejected` (the `sources/rejected` arrays) and `spots` (the `sources/spots` arrays, with the label names as `labels` and the settings as `settings`);
    - `visualizations.f0_im`, and the `trial_alignment_affine` and `trial_alignment_displacement` maps in `frame_info`;
    - the root attributes in `attrs`.
  - A part the file lacks is None or empty: `offlineZshifts` without an axial motion estimate, `z_depths` with an unknown depth, `user_rois` without annotations, the sources and `act_im_peaks` when no source was kept.
  - `ExperimentSummary.to_h5(path)` writes BandSILo's layout (`/row_major` 1), with any raster fields beside it, so reading the new file gives the same model. It does not add paths to a raster SILo or GIAnT-MATLAB file (`/row_major` 0).
- With `h5py`, MATLAB or another HDF5 reader, check the flag `/row_major` first. BandSILo writes `1`: `h5py` shapes are as listed. Raster SILo writes `0`, GIAnT-MATLAB's layout: MATLAB's `h5read` returns the listed sizes, and `h5py` shows the dimensions in reverse order (`dF_ls` as total frames x channels x sources).

### Conventions

- **Paths.** `Path{n}` is one group per imaging path (DMD), in trial-table order and numbered from 1.
- **Frames.** The `total frames` axis holds the frames of a path's analysis trials, one trial after the other in trial-table order. `frame_info/trial_num_frames` gives the number of frames of each trial, so its cumulative sum cuts any trace into trials. Raster SILo lists every trial of the trial table, with 0 for a trial without data. BandSILo lists only the trials that contributed frames, so after a skipped trial its entries no longer line up with the rows of the trial table. The frame rate is `params/analyzeHz` (200 Hz by default for raster SILo, 100 Hz for BandSILo).
- **Discarded frames.** `frame_info/discard_frames` flags the frames excluded from the analysis, for example for motion. Apply this flag to the traces instead of relying on NaN. Raster SILo sets `dF_ls` and `dF_denoised` to NaN at these frames in every channel and `events` only in the activity channel, and it leaves `F0` as fitted. BandSILo flags the frames at which a source's fluorescence is NaN.
- **Coordinates.** Positions are `[z_loc, y_loc, x_loc]`, zero-based, in the order of the image axes (fastz, rows, cols). `z_loc` is an index into the fastz axis, not a depth. `frame_line_idxs` is one-based, SLAP2's convention.
- **Channels.** BandSILo extracts activity from the first channel and leaves the other channels NaN. Raster SILo finds sources on the channel named by `params/activityChannel` (one-based) and also writes traces for the other channels it analyzed; a channel that was not analyzed is NaN.
- **Units (raster SILo).** Traces and `F0` are in the raw counts of the registered movie, in which each pixel is the weighted mean of its raw SLAP2 samples. A footprint sums to 1 over its pixels, so a trace is the source's fluorescence summed over its footprint. Dividing a trace by the same source's `F0` gives dF/F; because `F0` is the baseline under the footprint, this ratio depends on the footprint's extent (see [Known limitations and biases](#known-limitations-and-biases)). Dividing it by `F0_core` gives the dF/F of the source's 3 x 3 core, which does not (see [dF/F and the footprint's support](docs/source/silo.rst)).

### Layout

```
experiment_summary.h5
├── row_major                              layout flag: 1 from BandSILo, 0 from raster SILo
├── params/                                the run's settings
└── Path{n}/
    ├── Z_depths                           (fastz x 1)
    ├── sources/
    │   ├── spatial/
    │   │   ├── profiles                   (sources x fastz x rows x cols)
    │   │   ├── coords                     (sources x 3 [z_loc, y_loc, x_loc])
    │   │   └── spot_id                    (sources x 1; raster)
    │   ├── temporal/
    │   │   ├── dF_ls                      (sources x channels x total frames)
    │   │   ├── dF_denoised                (sources x channels x total frames)
    │   │   ├── events                     (sources x channels x total frames)
    │   │   ├── F0                         (sources x channels x total frames)
    │   │   ├── SNR                        (sources x 1)
    │   │   ├── kinetic_score              (sources x 1; raster)
    │   │   └── kinetic_n_events           (sources x 1; raster)
    │   ├── spots/                         (raster; one entry per spot)
    │   │   ├── label                      (spots x 1)
    │   │   ├── n_sources                  (spots x 1)
    │   │   ├── event_corr                 (spots x 1)
    │   │   ├── n_events                   (spots x 1)
    │   │   ├── K                          (spots x 1)
    │   │   ├── power                      (spots x 1)
    │   │   ├── bic_gain                   (spots x 1)
    │   │   ├── cloud_major_px             (spots x 1)
    │   │   ├── cloud_minor_px             (spots x 1)
    │   │   ├── center_row                 (spots x 1)
    │   │   └── center_col                 (spots x 1)
    │   └── rejected/                      (raster; only when sources were removed)
    │       ├── seed_coords                (removed x 3 [z_loc, y_loc, x_loc])
    │       ├── kinetic_score              (removed x 1)
    │       ├── kinetic_n_events           (removed x 1)
    │       ├── weak                       (removed x 1; with the evidence test)
    │       ├── SNR                        (removed x 1; with the evidence test)
    │       └── event_rate                 (removed x 1; with the evidence test)
    ├── user_rois/
    │   ├── labels                         (rois x 1)
    │   ├── mask                           (rois x fastz x rows x cols)
    │   ├── F                              (rois x channels x total frames)
    │   └── Fsvd                           (rois x channels x total frames)
    ├── visualizations/
    │   ├── mean_im                        (channels x fastz x rows x cols)
    │   ├── act_im                         (fastz x rows x cols)
    │   ├── act_im_peaks                   (peaks x 3 [z_loc, y_loc, x_loc])
    │   └── F0_im                          (channels x fastz x rows x cols; raster)
    ├── global/
    │   └── F                              (channels x total frames)
    └── frame_info/
        ├── trial_num_frames               (trials x 1)
        ├── frame_line_idxs                (total frames x 1)
        ├── discard_frames                 (total frames x 1)
        ├── offlineXshifts                 (total frames x 1)
        ├── offlineYshifts                 (total frames x 1)
        ├── offlineZshifts                 (total frames x 1; band)
        ├── onlineXshifts                  (total frames x 1)
        ├── onlineYshifts                  (total frames x 1)
        ├── onlineZshifts                  (total frames x 1)
        ├── trial_alignment_affine         (trials x 2 x 3; raster)
        └── trial_alignment_displacement   (trials x 2 x rows x cols; raster, patchwise alignment)
```

### Fields

Paths below are relative to `Path{n}/` unless they start at the root.

| Field | Size | Type | Description |
| --- | --- | --- | --- |
| `/row_major` | 1 x 1 | uint8 | Layout flag: `1` = sizes below match the `h5py` shape; `0` = they match MATLAB's `size()`, and `h5py` shows them reversed. |
| `/params` | — | group | The run's settings, for example `analyzeHz` and `peakth`. Raster SILo writes the `params` struct that GIAnT-MATLAB's SILo saves, under its names (`tau_s`, `activityChannel`, `validKernel`, `interTrialAlignment`, ...). A setting that GIAnT-MATLAB does not have is added only when its value departs from GIAnT-MATLAB's algorithm, for example `seedFit`, `footprintVariance` and `baselineSource`, so a run with GIAnT-MATLAB's algorithm has exactly GIAnT-MATLAB's fields. BandSILo writes its own settings (`decayTau_s`, `trace_max_iter`, ...). |
| root attributes | — | strings | *Raster, when the baseline is not GIAnT-MATLAB's algorithm throughout.* `baseline_source`, `baseline_mode` and `localization_baseline` name the baseline that was used. `network_baseline` (JSON) lists, for each trial and path, the baseline file and the network checkpoint that extraction used, and `localization_network_baseline` those that source finding used. Each of the two is written only when its stage used the network's baseline, so either can be absent. |
| `Z_depths` | fastz x 1 | float | Depth of each imaging plane. Raster SILo writes it only when the depth is known. |
| `sources/spatial/profiles` | sources x fastz x rows x cols | float | Footprint of each source: its weight at every pixel. Raster SILo fits a footprint in each trial and saves their average, which sums to 1. BandSILo fits one footprint per source to all trials together. |
| `sources/spatial/coords` | sources x 3 | float | Centre of each source. Raster SILo: the footprint-weighted centroid of `profiles`. BandSILo: the centre of the Gaussian fitted to the source, which can differ from the centroid of its footprint. |
| `sources/spatial/spot_id` | sources x 1 | integer | *Raster.* The spot each source belongs to, numbered from 1. A spot is a set of kept sources whose centres lie within 2.5 px of one another (single linkage); a source without such a neighbour is a spot of one. |
| `sources/temporal/dF_ls` | sources x channels x total frames | float | Change in fluorescence from a least-squares fit of the footprints to the data, without a model of the time course. It has no event threshold, so small events enter it in proportion to their size, but it is noisier than `dF_denoised` and more susceptible to mixing of overlapping sources. |
| `sources/temporal/dF_denoised` | sources x channels x total frames | float | Change in fluorescence from the fitted model: the events convolved with the indicator's decay. BandSILo's trace also contains the decay of an initial state fitted at each trial's first frame, which is not among the saved `events`, so convolving its `events` does not reproduce the trace near the start of a trial. The event penalty drops events near the noise level, so small events are systematically missing from this trace and from `events` (see [Known limitations and biases](#known-limitations-and-biases)). |
| `sources/temporal/events` | sources x channels x total frames | float | Fitted event amplitudes, nonnegative. BandSILo's leave out the initial state fitted at each trial's first frame (see `dF_denoised`). |
| `sources/temporal/F0` | sources x channels x total frames | float | Baseline of each source, the fluorescence under its footprint without activity. |
| `sources/temporal/F0_core` | sources x channels x total frames | float | *Raster.* Baseline of each source's core, the 3 x 3 pixels around its footprint's peak, in the units of the traces: a trace divided by it is the dF/F of the core, which does not depend on the footprint's size. |
| `sources/temporal/SNR` | sources x 1 | float | Signal-to-noise ratio of each source. From raster SILo: the SD of its denoised activity over its noise, averaged over trials. |
| `sources/temporal/kinetic_score` | sources x 1 | float | *Raster.* Result of the kinetics test: the average of the source's strongest transients one decay time constant (`params/tau_s`) after their peak, relative to the peak and divided by the indicator's exp(-1). About 1 for the indicator's kinetics, about 0 for one-frame transients, NaN with fewer than 5 transients. |
| `sources/temporal/kinetic_n_events` | sources x 1 | integer | *Raster.* Number of transients averaged for `kinetic_score`. |
| `sources/spots` | — | group | *Raster.* One entry per spot, saying whether a spot of several sources is several synapses, one source cut in two, or one extended object. The annotation does not change the sources or their traces; an analysis that needs one trace per object can merge a spot's sources. The attribute `labels` lists the label names and `settings` (JSON) the settings. `giant silo-spots TABLE` annotates an existing summary again. |
| `sources/spots/label` | spots x 1 | integer | Zero-based index into the `labels` attribute. The labels are tried in this order, and the first that applies is given: `single` (one source); `close_pair` (the events' positions form separate clusters, `K` of 2 or more: separate sources, about 2 px apart or more, that are active independently); `merge` (one source cut in two: `event_corr` at or above the setting `spot_split_corr`, 0.3 by default, or one cloud of event positions no wider than a point source's); `continuum` (one cloud wider than a point source's although the test had the power to see separate points: one object whose events occur at varying positions, or sources less than about 1.5 px apart, which the tests cannot tell from it); `undecided` (too few strong events, or too little power, to tell). Separate clusters therefore take precedence over a high correlation. |
| `sources/spots/n_sources` | spots x 1 | integer | Number of sources in the spot. |
| `sources/spots/event_corr` | spots x 1 | float | Mean pairwise correlation between the event trains of the spot's sources, each smoothed over 3 frames. At or above `spot_split_corr` (0.3 by default) the spot is labelled `merge`, unless the events' positions form separate clusters (`K` of 2 or more), which gives `close_pair`. NaN for a spot of one source. |
| `sources/spots/n_events` | spots x 1 | integer | Number of single events whose positions were measured in the registered movie; 0 when the test did not run, as for a spot of one source. |
| `sources/spots/K` | spots x 1 | integer | Number of clusters that the events' positions form (1 to 3, chosen by BIC); 0 when the test did not run. |
| `sources/spots/power` | spots x 1 | float | Chance that the test would have found separate clusters had the events come from points at the sources' positions, by simulation. |
| `sources/spots/bic_gain` | spots x 1 | float | Gain in BIC of separate clusters over a single one. |
| `sources/spots/cloud_major_px`, `cloud_minor_px` | spots x 1 | float | Width of the cloud of event positions fitted as one cluster: its intrinsic SDs along the long and the short axis, in pixels. |
| `sources/spots/center_row`, `center_col` | spots x 1 | float | Centre of the spot in the common frame, zero-based. |
| `sources/rejected` | — | group | *Raster.* Candidate sources that were fitted and then removed, by the kinetics test or by the evidence test. The group exists only when any were removed. They were fitted together with the kept sources, so the kept sources' traces are those of the joint fit. Their traces are not saved. |
| `sources/rejected/seed_coords` | removed x 3 | float | Pixel at which each removed source was seeded. |
| `sources/rejected/kinetic_score`, `kinetic_n_events` | removed x 1 | float, integer | As under `sources/temporal`. |
| `sources/rejected/weak` | removed x 1 | 0/1 | `1` if the evidence test removed the source (too low an SNR or too few events per minute), `0` if the kinetics test did. Written with `SNR` and `event_rate` when the evidence test is on, which is the default with the network baseline. |
| `sources/rejected/SNR`, `event_rate` | removed x 1 | float | The removed source's SNR and its events per minute. |
| `user_rois/labels` | rois x 1 | string | Labels of the manually drawn ROIs, from `annotations/annotations.h5`. Raster SILo writes the `user_rois` group only when the session has annotations; BandSILo always writes it, with zero ROIs when there are none. |
| `user_rois/mask` | rois x fastz x rows x cols | 0/1 | Mask of each ROI. |
| `user_rois/F` | rois x channels x total frames | float | Fluorescence of each ROI. |
| `user_rois/Fsvd` | rois x channels x total frames | float | ROI signal after the SVD projection. NaN from BandSILo, which does not compute it. |
| `visualizations/mean_im` | channels x fastz x rows x cols | float | Mean registered image of each channel. From raster SILo it is NaN outside the imaged pixels. |
| `visualizations/act_im` | fastz x rows x cols | float | Activity image in which sources were found, combined over trials. |
| `visualizations/act_im_peaks` | peaks x 3 | float | Peaks of the activity image used as seeds. Raster SILo: one row per kept source, in the order of the sources, with `z_loc` 0. BandSILo: every detected peak, before the fit orders the sources and drops weak ones, so the rows do not correspond to the sources; `z_loc` is the peak's plane. |
| `visualizations/F0_im` | channels x fastz x rows x cols | float | *Raster.* Baseline image: the mean over trials of each pixel's baseline (`per_trial_F0_im` in the per-trial file). NaN outside the analyzed pixels. Not written with `f0_im_trim_s=None`. |
| `global/F` | channels x total frames | float | Fluorescence of the whole field. |
| `frame_info/trial_num_frames` | trials x 1 | integer | Frames contributed by each analysis trial. Raster SILo: one entry per trial of the trial table, 0 for a trial without data. BandSILo: one entry per trial that contributed frames; trials without frames are left out. |
| `frame_info/frame_line_idxs` | total frames x 1 | integer | Raw line index of each frame, one-based (SLAP2's line numbering). |
| `frame_info/discard_frames` | total frames x 1 | 0/1 | Frames excluded from the analysis, for example for motion. Not every trace is NaN at these frames (see Conventions). |
| `frame_info/offlineXshifts`, `offlineYshifts` | total frames x 1 | float | Displacement of each frame found by registration, in pixels, with GIAnT-MATLAB's sign convention. From raster SILo it includes the trial's shift to the common frame. |
| `frame_info/offlineZshifts` | total frames x 1 | float | *Band.* Axial motion found by registration. Raster SILo writes it only when the registration estimated axial motion. |
| `frame_info/onlineXshifts`, `onlineYshifts`, `onlineZshifts` | total frames x 1 | float | Offsets applied by SLAP2's online motion correction during the recording. |
| `frame_info/trial_alignment_affine` | trials x 2 x 3 | float | *Raster.* Map `A` from the common frame, in which sources are defined, to each trial's registered image, in zero-based pixels: `[row; col]_trial = A[:, 0:2] @ [row; col] + A[:, 2]`. A shift with rigid alignment; with patchwise alignment only the affine part of the map. NaN for trials that were not aligned. |
| `frame_info/trial_alignment_displacement` | trials x 2 x rows x cols | float | *Raster, patchwise alignment (the default).* The full map as a displacement field: the common-frame pixel `[row, col]` is read from the trial's registered image at `[row, col] + displacement[trial, :, row, col]`. NaN for trials that were not aligned. |

### `per_trial_summary.h5`

Raster SILo writes this file; BandSILo does not. Its trial axis has one entry for every analysis trial of the trial table. The images and peaks come from source finding and alignment, and are NaN for a trial that was not imaged or not aligned. The footprints, the row and column of the positions, the SNR and `per_trial_F0_im` come from extraction, and are NaN for a trial that was not source-extracted, for example one with fewer than `min_frames` frames; such a trial can still have frames, images and peaks. Three fields are never NaN: `z_loc` of `per_trial_coords` is 0 for every trial and source, and `per_trial_num_peaks` and `per_trial_F0_coverage` are 0 where there is nothing to count. The padding rows of `per_trial_act_im_peaks` are NaN in all three columns. `frame_info/trial_num_frames` in the experiment summary counts the frames loaded for a trial and does not say whether it was extracted; a trial was extracted when its slice of `per_trial_profiles` is not NaN. Images and positions are in the common frame.

```
per_trial_summary.h5
├── row_major                              0
└── Path{n}/
    ├── sources/
    │   ├── spatial/
    │   │   ├── per_trial_profiles         (trials x sources x fastz x rows x cols)
    │   │   └── per_trial_coords           (trials x sources x 3 [z_loc, y_loc, x_loc])
    │   └── temporal/
    │       └── per_trial_SNR              (trials x sources)
    ├── user_rois/                         (with user ROIs)
    │   ├── per_trial_F0                   (rois x channels x trials)
    │   └── per_trial_F0_coverage          (rois x trials)
    └── visualizations/
        ├── per_trial_mean_im              (trials x channels x fastz x rows x cols)
        ├── per_trial_act_im               (trials x fastz x rows x cols)
        ├── per_trial_act_im_peaks         (trials x max_peaks x 3 [z_loc, y_loc, x_loc])
        ├── per_trial_num_peaks            (trials x 1)
        └── per_trial_F0_im                (trials x channels x fastz x rows x cols)
```

`per_trial_profiles`, `per_trial_coords` and `per_trial_SNR` are each trial's footprints, centres and SNR, of which the experiment summary holds the averages. `per_trial_profiles`, mostly zeros, is stored deflate-compressed in chunks of one image column; readers that use the HDF5 library, MATLAB's `h5read` included, see the same values. `per_trial_act_im_peaks` lists the peaks of each trial's activity image, padded with NaN to the largest count, and `per_trial_num_peaks` gives the count. `per_trial_F0_im` is each analyzed pixel's baseline averaged over the trial's frames that were not discarded, leaving out `f0_im_trim_s` (1 s) at each end of the trial (all of them when the trim would leave none); `user_rois/per_trial_F0` is its mean over each ROI's mask, and `per_trial_F0_coverage` the share of the mask's pixels that have a value.

The inputs (`trial_table.h5`, `*_ALIGNMENTDATA.h5`, `annotations.h5`, `bandRegLookupTable.h5`) are described field by field in [File formats](docs/source/file_formats.rst).

## Release notes: SLAP2 source extraction in Python (November 2026)

GIAnT-Python now processes SLAP2 raster (multi-ROI) recordings from raw data to activity traces without MATLAB. It builds the trial table, corrects motion, finds the sources and extracts the activity of each one. A *source* is a small spot that brightens when glutamate is released there, in most recordings a single synapse. This section describes what changed relative to GIAnT-MATLAB, how the results compare, how long processing takes, and what we know to be imperfect. The commands are in the sections above and in [SILo for SLAP2 raster recordings](docs/source/silo.rst).

### What the pipeline does

1. **Registration** corrects brain motion within each trial and writes one movie per trial and imaging path.
2. **Baseline** (optional) predicts, for every pixel and frame, the fluorescence expected if no glutamate were being released.
3. **Source finding** builds an image of where activity occurred in each trial, aligns the trials to each other, and places a candidate source on each spot of activity.
4. **Extraction** fits each source's shape (its *footprint*) and its activity over time, separating the activity of neighbours. A test of each trace's time course then rejects candidates whose transients decay faster than the indicator can; candidates with too few transients to judge are kept.
5. **Inspection**: `giant view` shows the sources on the activity images and, for each trial, the movie, the fitted activity and what the fit left unexplained.

The output files have GIAnT-MATLAB's layout, so code that reads `experiment_summary.h5` works unchanged; the fields are described under [Output: the experiment summary](#output-the-experiment-summary). Without the baseline of step 2, GIAnT-Python follows GIAnT-MATLAB's method. It differs in seeding, footprints and alignment, which can each be set to GIAnT-MATLAB's behaviour, and in running its fits until they have settled where GIAnT-MATLAB stops after a fixed number of steps. Matched settings therefore give closely agreeing results, not identical ones.

### What changed relative to GIAnT-MATLAB

**A learned baseline.** Every value this pipeline reports is a change relative to a baseline (F0): the fluorescence a pixel would show without glutamate release. The baseline drifts with bleaching, with residual motion and with slow changes in the tissue. GIAnT-MATLAB estimates it twice: with a running median of each pixel when it looks for sources, and with a slowly varying curve fitted together with the activity when it extracts traces. Both estimates are influenced by the activity they are meant to exclude. Where a synapse is active often, part of its signal is taken into the baseline, and a fitted baseline can also be lowered so that noise is explained as small events. On a control recording of GFP, which shows no glutamate signals, the fitted baseline came out about 13% too low where we had added artificial events.

GIAnT-Python can instead take the baseline from a neural network, the [F0 network](https://github.com/AllenNeuralDynamics/slap2-F0-network), which reads the registered movie and predicts the baseline and noise SD of every pixel and frame. On the same control recording the baseline of `s8_ft` is within 0.2% of the truth (2 to 3% below with `s6_ft`); on two held-out GFP recordings the current network, `iGluSnFR4f_80Hz_v3`, is 1.5 to 1.7% below it where nothing is active (`iGluSnFR4f_80Hz_v2`: 0.1 to 0.2% below; `iGluSnFR4f_80Hz_v1`: 0.2 to 0.4% below; `s8_ft`: 0.05 to 0.08% above). The network is used when baselines are supplied (`giant silo TABLE --baseline-dir DIR`) or a model file is given (`--f0-ckpt PATH`). With `iGluSnFR4f_80Hz_v3` the events that we had added measure 1.00 of their true size (the small ones 0.85; `iGluSnFR4f_80Hz_v2` 0.93 and 0.73), and activity that many synapses share stays in the traces. It first fits what the whole field shares, movement and slow changes of light, and then estimates each pixel's own change. `iGluSnFR4f_80Hz_v3` (public at [release `iGluSnFR4f_80Hz_v3`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v3); the earlier ones at [`iGluSnFR4f_80Hz_v2`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v2), [`iGluSnFR4f_80Hz_v1`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v1), [`s8_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s8_ft) and [`s7_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s7_ft)) is built for SLAP2 multi-ROI recordings of iGluSnFR4f at 80 Hz: the baseline at a frame never sees the 8 frames on either side of it (17 frames, ±100 ms) at the pixel and its neighbours within 4 pixels. Slower indicators, whose events outlast that window, need their own network. For iGluSnFR4s it is `iGluSnFR4s_80Hz_v1` ([release](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4s_80Hz_v1)): 46 frames on either side (±575 ms), 0.3 to 0.6% below the truth on the two held-out GFP recordings. SILo takes its decay (`tau_s`) from the recording's indicator (iGluSnFR4f 24 ms, iGluSnFR4s 153 ms; `--set tau_s=...` overrides it) and warns when the baselines were made for another indicator.

**A simpler fit.** With the network's baseline, extraction no longer estimates a time-varying baseline of its own. The fit keeps the time course of the network's baseline and adjusts a single scale factor per pixel, which stays close to 1 in practice. Fewer quantities are estimated from the same data, and the baseline can no longer change its time course to absorb activity; its level at each pixel is still fitted together with the sources. Extraction also runs faster.

**Source finding against measured chance.** With the network's baseline, the image of activity is computed relative to that baseline directly; GIAnT-MATLAB subtracts each pixel's surroundings at this step to remove slow background changes, which also removes part of the signal. Each trial's image is then calibrated against simulated movies that have the trial's baseline and noise but no activity, so that its values express how far a spot exceeds what noise alone produces. The trials' images are combined, and candidates are accepted above a fixed threshold on the combined image.

**Seeding.** Each spot in the activity image is fitted with a small bell-shaped profile to place a candidate source. GIAnT-MATLAB fits all spots of an imaging path together and stops after a fixed number of steps, which takes minutes per path and often seeds a source lying between pixels two or three times. GIAnT-Python fits each spot on its own until the fit has settled, which takes seconds. Further candidates are then placed where this first fit left activity unexplained, and such a candidate is discarded if it ends within 1.5 pixels of one already placed. In tests with artificial sources at known positions this removed nearly all duplicates, while pairs 2 pixels or more apart were still separated.

**Wider footprints and local alignment.** A footprint may now extend over 5 x 5 pixels instead of 3 x 3; on real recordings a third to two thirds of the footprints were wider than the smaller window could represent. Trials are aligned to each other with a smooth map of local displacements instead of one shift for the whole field, which matters when the tissue deforms between trials.

**Running at scale.** The many small fitting problems of a recording can be solved on separate machines or one after another on a single machine. The results are identical as long as the numerical settings (threads per process, precision, CPU or GPU) are the same. In the cloud, registration, the network's prediction and extraction run as separate steps, so a later step can be repeated without redoing the earlier ones.

### How the results compare with GIAnT-MATLAB

With settings matched to GIAnT-MATLAB's the two implementations agree closely: on sparse recordings the traces of matched sources correlate at 1.00 and amplitudes agree within 1%. The defaults differ, and the number of sources differs with them. The table counts the sources kept in the first three minutes of three recordings, both imaging paths together.

| recording | GIAnT-MATLAB | GIAnT-Python, fitted baseline | GIAnT-Python, network baseline |
|---|---|---|---|
| sparse (878030) | 73 | 73 | 43 |
| intermediate (885233) | 143 | 135 | 72 |
| dense (780125) | 440 | 355 | 269 |

- **Fitted baseline.** GIAnT-Python finds as many sources as GIAnT-MATLAB on the sparse recording and about 20% fewer on the dense one. About three quarters of the sources missing there lie within 2 pixels of a source that GIAnT-Python kept. Without the 1.5 pixel rule a single source is often seeded twice, so some of these pairs were duplicates; others are probably real neighbours, and we could not determine the proportions.
- **Network baseline.** GIAnT-Python keeps 40 to 50% fewer sources than GIAnT-MATLAB. More than eight in ten of them are also found with the fitted baseline; the difference is candidates that drop out under the stricter threshold applied with the network baseline. On the dense recording most of these are candidates that the time-course test rejects in any case: with the fitted baseline it rejects a quarter to more than half of the candidates there, with the network baseline almost none. On the sparser recordings the sources that drop out had passed the test, and we cannot tell from real recordings how many of them are real.
- **Control recording.** On GFP, where every source found is false, the fitted baseline gave three false sources per path and the network baseline none. Of artificial sources added to that recording, 99% were found with the fitted baseline and 97% with the network baseline.

Values read from the outputs also shift. With the network baseline, the baseline of matched sources is 10 to 20% higher and their events are 10 to 15% smaller than with the fitted baseline, so dF/F is about two thirds of the earlier value. The wider footprints lower dF/F by a further 5 to 15%, because the baseline is now taken over a larger area around each source while the events at its centre are unchanged. Comparisons of dF/F across pipeline versions therefore need the same settings on both sides.

### Processing time

Times are minutes of processing per minute of recording with two imaging paths, measured on three-minute excerpts.

| step | machine | minutes per recorded minute |
|---|---|---|
| registration | one cloud GPU (48 GB) | 2 to 7 |
| network baseline | the same GPU | 7 to 10 (about 3 with `slap2-f0 predict-registered --fast`, since v0.1.13) |
| source finding and extraction | 32 processor cores | 4 to 5 |
| all steps | | 15 to 20 |

Source finding and extraction take about as long as in GIAnT-MATLAB on sparse recordings (5 minutes per recorded minute there) and about a fifth as long on the dense one (25 minutes there). On a workstation the dense recording took 7 minutes per recorded minute against 17 with GIAnT-MATLAB. The network's prediction is now the slowest step, and it takes several times longer on a desktop GPU with 8 GB of memory, so baselines are better computed in the cloud.

### Known limitations and biases

- **The baseline at active sources.** With `s8_ft` the baseline on the uninjected GFP control recording is 0.14% above the movie at source locations and 0.17% above at displaced controls (`s7_ft`: 1.7% below; `s6_ft`: 2.2% below; the comparisons above were made with `s6_ft`), and predicted noise variance increases by only 5.3% on event frames (`s7_ft`: 15.3%). At active sources, `s8_ft`'s baseline still rises by 16% of the mean added activity (about half at the least active 1–2% sources, near zero above 8%), without following the events' time course (`s7_ft`: +17%; `s6_ft`: −8% to −12%). `s8_ft` and `s7_ft` are fine-tuned with real-window loss masked during activity (`s8_ft` also masks footprint support in Stage 2 and constrains active sources from GFP copies and virtual trials).
- **Small events are lost or overestimated.** Events well above the noise are found in more than nine cases in ten and sized within a few percent. The event (L1, sparsity) penalty keeps an event only where the evidence for it exceeds a threshold, and the debias refit does not restore the events it dropped, so events near the noise level are found about half the time, and those that are found appear about a quarter too large, because noise helps them over the threshold. Summed over events, `events` and `dF_denoised` recover 0.67 to 0.82 of the size of injected events of 0.25 to 1 unit sizes, against 0.91 to 1.00 of larger ones (three recordings, December 2026). `dF_ls` has no threshold and keeps small events in proportion to their size (relative to the baseline, which both traces share), but it is noisier and more susceptible to mixing of overlapping sources. Lowering `lam_z` from 1.5 to 1 raises the recovery of the smallest events to 0.79 to 0.94, with 2.7 times the false events on the GFP control and an F0 3 to 8% lower; the default stays at 1.5. See [The denoised and least-squares traces](docs/source/silo.rst#the-denoised-and-least-squares-traces).
- **Event sizes with the two baselines differ.** On real recordings events come out 10 to 15% smaller with the network baseline than with the fitted one, more than the 3 to 6% seen for artificial events. The cause is not established, and we do not yet know which is closer to the truth for real events.
- **Two effects of the settings**, described above: dF/F depends on the footprint size, and a weaker source within about 1.5 pixels of a stronger one is usually not seeded separately.
- **Source positions vary more between trials** with the network baseline (about 0.2 pixels against 0.12 to 0.19), for reasons we have not identified.
- **Trial edges.** Baselines are least certain in the first and last two seconds of a trial, where less of the surrounding recording is available.
- **Scope.** Use `giant annotate-raster` to draw soma and plain ROIs on raster recordings. Recordings other than SLAP2 raster and Band Scan, registration of Band Scan recordings, and a few raster registration options (`refStackTemplate`, `isReVolt`, integration ROIs) still require GIAnT-MATLAB.

### Change of 17 December 2026: frames discarded for focal shifts

SILo now discards frames by their loss of in-focus structure rather than by the registration's `recNegErr` (`motion_discards='focus'`). Each registered frame of each channel is fitted as a gain times the mean image of its 10 s chunk plus a share of that image's structure finer than 8 pixels (2 µm); the loss is the share of the fine structure the frame lacks relative to its gain. A frame is discarded when the loss, pooled over both channels and over the trial's paths, is at least 10% (`focus_loss_thresh`) and 4 robust SDs above the trial's noise (`focus_z_thresh`); neighbouring frames above half the threshold are discarded with it. Frame-wide changes of brightness, to which `recNegErr` mostly responds, leave the loss unchanged and are kept.

On focal shifts injected into the registered frames of 885233 and 780125 that dimmed the in-focus structure by 10%, the rule discarded 96 to 100% of the affected frames, against 1 to 2% for `recNegErr` at the same share of discarded frames. On the GFP control 847983 with 60 injected sources per path and 77 injected focal shifts, SILo found 9 false sources over both paths with the rule, 44 with `recNegErr`, 96 without discards and 4 when exactly the injected frames were discarded; recovery of the events outside the shifts did not change. The injected shifts were modelled from the recordings' own mean images, without rebuilt reference stacks, which favours a statistic of fine structure. On the two recordings the rule discards 0.41% (885233) and 0.15% (780125) of the frames more than 2 s from a trial's ends.

Registration saves each frame's gain and loss in the alignment file (`focusGain`, `focusLoss`, frames x channels), at about 5 s per trial-path of 885233 (1,406 frames of 734 x 312 pixels). For trials registered before, or by GIAnT-MATLAB, `giant focus-stats <motion_correction folder>` saves them beside each movie (`<trial>_FOCUS-80Hz.h5`, ignored once the trial is registered again); SILo does the same for its trial-paths before it localizes them, once per run (8 to 18 s per trial-path on 885233, 780125 and 847983, in parallel). Where the folder cannot be written, every load of a trial-path computes them again from the movie, which made the trial loads of a SILo run on 847983 twice as slow. The F0 export and the viewer use the rule a run recorded (`motionDiscards` in the summary's params; runs that recorded none used `recNegErr`). The F0 network's preparation of its inputs follows the run's rule: `giant silo --f0-ckpt` passes it to `slap2-f0 predict-registered` (`--motion_discards`, with its thresholds; slap2-F0-network from 17 December 2026, which reads the saved loss or computes it as SILo does), saves the loss beside the movies first, and records the rule with each baseline, so that baselines predicted with `recNegErr`'s discards are refused by runs with the new rule. `giant export-f0-injected` (the GFP kind of training data) discards by the new rule too (`--motion-discards recnegerr` for the earlier one), and every exported trial records its rule (`motionDiscards` and its thresholds). Spine images and calibration still discard by `recNegErr`, as does GIAnT-MATLAB. `--set motion_discards=recnegerr` restores the earlier rule, and comparisons with GIAnT-MATLAB should set it; stages run with it keep their earlier hashes.

### Change of 17 December 2026: motion discards near the trial ends

Before deciding which frames to discard for motion, SILo, the F0 export, spine images, calibration and the viewers subtract a 4 s running median from the registration's `recNegErr`. That median's window is now cut at the ends of a trial (MATLAB's `medfilt1(..., 'truncate')`) instead of being padded with zeros. The zero padding pulled the median toward zero within 2 s of either end, so most discarded frames lay there. On 885233 (14 trials of 17.6 s), 77% of the discarded frames were within 2 s of a trial end, and the share of frames discarded falls from 1.47% to 0.39%; on 780125 (39 trials of 28 s) it falls from 2.32% to 1.66%. The stage version is now 4, so stages run by earlier versions are run again. GIAnT-MATLAB's `loadAndProcessTrialAsync` makes the same change.

### Changes since v0.1.13 (1 to 5 December 2026)

- **Calibrated event penalty by default with the network baseline** (2026-12-05): with `baseline_source='network'` the solver's event penalty is no longer the fixed `lam = 0.9` but each source's median fit statistic plus `lam_z = 1.5` normal-equivalent SDs, the SD predicted from the network's noise law (`lam_level='law'`: the slope of the network's variance against the baseline, fitted per trial from the baseline file's `/sd`, times a constant `law_correlation = 2.15` for the correlations between neighbouring pixels and frames), with the activity fit's variance held (`activity_variance='fixed'`). On injected ground truth from four recordings and two rigs it gave 136 to 142 false events per source per minute against 149 to 158 with the fixed penalty, and bright sources (F0 above 1,500) recovered 0.80 of events of 1.5 to 2 unit sizes against 0.53 to 0.64. Trials whose baseline file has no `/sd`, or whose alignment file has no `varFacDS`, use the SD measured below the median (`lam_level='measured'`, #112), with a warning. `--set lam_z=0` restores the fixed penalty `lam`; comparisons with GIAnT-MATLAB should set it. Runs with the moving median are unchanged. See [A calibrated event penalty](docs/source/variance_and_interpolation.rst).
- **Registration undoes the online motion correction by default** (2026-12-04): `giant register` and `register_multiroi` use `compensate_online=True` for SLAP2 recordings; `--no-compensate-online` gives GIAnT-MATLAB's default.

#### Performance of s8_ft versus earlier models

On held-out GFP ground truth without activity, **`s8_ft`** eliminates the systematic `1.7%` (`s7_ft`) and `2.2%` (`s6_ft`) baseline underestimation—landing within `0.14–0.17%` of the true mean—and more than triples `s7_ft`'s 8-frame baseline tracking gain over the static mean image (`-0.86%` MSE change vs `-0.27%` for `s7_ft` and `-0.08%` for `s6_ft`). By reading per-trial registration statistics (`*_REGSTATS-80Hz.h5`) and frame-by-frame sub-pixel motion blur, `s8_ft` keeps quiet-frame noise calibrated (`z_var = 0.996` on GFP, `0.972` on held-out sensor mice) while cutting spurious event-induced variance inflation threefold (`+5.3%` on event frames vs `+15.3%` in `s7_ft` and `+14.6%` in `s6_ft`). Where events are injected, `s8_ft` does not follow event time courses (`+0.5%` slope) and absorbs `+16.1%` of mean added activity into the static baseline level—slightly less than `s7_ft` (`+17.4%`) and nearly half of an identically trained control model without the statistics encoder (`+31.0%`), whereas `s6_ft` erred in the opposite direction (`-8.4%`). On held-out iGluSnFR4f recordings, `s8_ft` matches `s7_ft` on unmasked labeled dendrite (`4/8` mice each: `2/4` held-out test mice and `2/4` validation mice) and improves dim activity-free support (`-30.0%` vs `-24.2%`), with two practical caveats: like earlier models it still absorbs roughly half the mean shift of very weak (`1–2%`) sources, and it requires `*_REGSTATS-80Hz.h5` sidecars (`s7_ft` remains available when they are absent).

- **F0 network `s8_ft` and automatic `--fast` + `--sd` prediction** ([release `s8_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s8_ft) of slap2-F0-network).
  - `s8_ft` is now the current checkpoint (`slap2-f0 checkpoint s8_ft`); `s7_ft` and `s6_ft` remain available by name.
  - `giant silo --f0-ckpt` now passes `--sd` and `--fast` automatically (unless `--f0-out-frames` is given).
- **Support-independent core baseline (`F0_core`)** (#104): raster SILo writes `sources/temporal/F0_core` (the 3 × 3 core baseline in footprint units), giving a `dF / F0_core` normalization that does not depend on the footprint's support size (`--valid-kernel`).
- **Physics-grounded variance, spatial pooling, projected SNR, and clamped bicubic warping** (#88, #89, #102, #110; [Variance factors, spatial pooling, and sub-pixel interpolation](docs/source/variance_and_interpolation.rst)).
  - Localization consumes pooling-deattenuated network `/sd` when present (`localization_sd=True`; `solver_sd` for NMF extraction is optional and off by default, #102), alongside pooling-conserved 200 Hz kernel variance (`variance_mode='kernel'`), correlation-aware bounded-chunk WLS `snr_mode='projected'` with shortest-half centering, discard-masked `varFacDS`, and overshoot-free lower-bound-clamped bicubic across-trial resampling (`warp_interp='cubic_clamped'`).
- **Browser raster ROI annotation and WMF seeding:**
  - `giant annotate-raster` draws soma and plain ROIs on raster recordings in the browser (#106).
  - Port of MATLAB's `findSourcesWMF` (`peak_method='wmf'`, #105), and `silo` places trials by their frame origin when the ROIs change across a session (#95).
- **Speed and compression improvements across registration, SILo, and spine readout:**
  - Multi-trial single-GPU registration with `--gpu-workers` (#91).
  - Whole-trial multi-process preparation and solving on one machine (`--prepare-workers`, `--trial-workers`, #107), and reduced memory traffic in the SILo solver (#103).
  - Valid-pixel, tiled sparse-movie localization (#90, #96) and faster `nanmedfilt2` (#97).
  - Sleeping idle BLAS threads and worker-process patchwise refits in `silo-plan` (#100), faster `silo-collect` summary assembly (#98), and deflated per-trial footprint profiles (#94).
  - Truncated SVD for leading singular components in user-ROI denoising (#93).
  - Chunked baseline reads, vectorized trial percentiles, and worker processes for F0 images and permutations in `giant spine` (#92, #101).

### Changes since v0.1.12 (28 to 30 November 2026)

The comparisons and times in the sections above were measured before these changes, with `s6_ft`, unless stated otherwise.

- **The F0 network's weights are public** ([release `s7_ft`](https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s7_ft) of slap2-F0-network, MIT licence).
  - `s7_ft` is the current network. Its training recordings were extracted again with GIAnT-Python and `s6_ft`'s baseline, and it was fine-tuned on the movie with the loss masked during activity. For its biases, see "Known limitations" below.
  - `s6_ft` is kept, to reproduce results made with it.
  - `slap2-f0 checkpoint s7_ft` downloads a checkpoint once, checks its SHA-256 and prints its path. For use with `giant silo`, see [Run SILo on raster recordings](#run-silo-on-raster-recordings).
- **Faster baseline prediction** (slap2-F0-network#35): `slap2-f0 predict-registered --fast --prefetch 2`.
  - On a cloud GPU (L40S) the dense recording took 2.9 instead of 9.8 minutes per recorded minute.
  - The baselines equal the earlier ones to float16 rounding.
- **Faster extraction** (#57, #63, #64): the streamed run loads four trials ahead while earlier ones are solved (`--load-workers`, default 4), and it reads a continuous recording's layout once per file. On 32 cores, source finding and extraction took 460 instead of 739 s on the dense recording, and 321 instead of 829 s on the intermediate one. The results are identical.
- **More sources with the network baseline** (#61): see the next section.
- **Registration at the DMD curtain** (#69). Online motion correction can move a pixel behind the DMD's curtain, where its samples receive no light. Such samples were averaged into the frames as if they were valid, which left dark columns at the edge of an ROI. In the dense recording these were the last 6 to 12 columns of one ROI from its 30th acquisition on. These samples are now left out, so the registered movies of affected recordings change at those edges; other recordings are unchanged.
- **Spine size** (#43, #60, #62, #65, #70, #71): `giant spine` reads spine sizes, and their trends over a session, from the network's baseline. `giant silo` now writes per-trial F0 images (`per_trial_F0_im`), so a run's summaries are enough for the readout. See [Spine size](docs/source/spine.rst).
- **Spots of several sources** (#72): every run annotates groups of sources within 2.5 pixels as a merge, a continuum, a close pair or undecided. The sources and traces are unchanged.
- **Training data for the F0 network** (#59, #67, #68, #77 to #82): `giant export-f0`, `giant export-f0-injected` and `giant export-f0-layout`. See [Training data for the F0 network](docs/source/f0_export.rst).
- **Smaller changes:**
  - A trial too short for the bootstrap null is left out of localization instead of failing the run (#76).
  - `ExperimentSummary.from_h5` reads raster SILo summaries (#75).
  - Seeding options for dim sources, off by default (#58).
  - Fixes to `giant view` (#54).

### Change of 28 November 2026: more sources with the network baseline

With the network's baseline, sources are now seeded at threshold 3, as with the fitted baseline, instead of 8. A source seeded less than 2 units above the threshold is kept only if the time-course test finds at least 2 events per minute in its trace; stronger seeds are kept as before (GIAnT-Python#51). Of artificial sources added to the GFP control recording, those at about a quarter of the standard event size are now found in all cases instead of 62%, and dim sources of that size 2 to 4 pixels from a brighter one in a third of cases instead of none; the control recording gives 5 false sources per imaging path instead of none (3 without the exemption of strong seeds). On the three recordings above the network baseline now keeps 128, 182 and 579 sources instead of 43, 72 and 269 (the event-rate rule removes none of the earlier default's sources), and source finding and extraction take 1.6 to 3 times as much processor time. `--peak-th 8 --min-source-event-rate 0` gives the earlier behaviour.

### Open directions

1. **The next F0 network.** `iGluSnFR4f_80Hz_v1` (2026-12-28) is cheaper and closer to eight real recordings than `s8_ft`. `iGluSnFR4f_80Hz_v2` (2026-12-29) has a lower error on held-out GFP recordings, gives no false sources there (`iGluSnFR4f_80Hz_v1`: 2) and is steadier on very bright objects such as the cell body; on eight real recordings it is level with `iGluSnFR4f_80Hz_v1`. But it takes much of the activity that many synapses share into F0. `iGluSnFR4f_80Hz_v3` (2027-01-01) keeps that activity in the traces and measures small events closer to their size; where nothing is active its F0 is about 1.5% too low, and light that changes within about 3 s is not followed. iGluSnFR4s has its own network since 2026-12-30, `iGluSnFR4s_80Hz_v1`: its baseline does not follow the slow events, but it is 2 to 5% off at active sources. Sources with only small iGluSnFR4s events are still often missed with either network. The seeding's calibrated event strength finds about half more of them among injected events, but not more sources in the one real iGluSnFR4s recording tested. `s8_ft` takes the per-pixel statistics that registration saves (`*_REGSTATS-80Hz.h5`) and sub-pixel motion blur as inputs, and removes the uninjected GFP bias while cutting noise inflation threefold; reducing the remaining baseline rise on small 1–2% events and collecting additional GFP ground-truth sessions remain open.
2. **Spine size.** The baseline fluorescence at a synapse scales with the amount of indicator, and so with the amount of membrane, in its footprint. We are building a readout of spine size, and of its change over a session, from the network's baseline.
3. **Event sizes and dF/F.** Measure the accuracy of event sizes in dense activity against ground truth, and settle on a definition of dF/F that does not depend on the footprint size.
4. **Dim sources.** Establish, on recordings with ground truth, how many real sources the stricter detection loses.
5. **Speed and memory.** Prediction is about three times faster with `--fast` (now passed automatically by `giant silo --f0-ckpt`) and extraction loads trials ahead. The aim is 2 minutes of prediction per recorded minute, against about 3 now, and lower memory per worker.
6. **Coverage.** Port the remaining recording types and registration options, and provide a single cloud pipeline that runs all steps for a session.

## Reference

Documentation provenance.[^documentation]

- [API, configuration, and staging](docs/source/migration.rst)
- [Trace estimation, controls, and scientific caveats](docs/source/traces.rst)
- [File formats, coordinates, and MATLAB interoperability](docs/source/file_formats.rst)
- [Architecture and module ownership](docs/source/architecture.rst)
- [SILo for SLAP2 raster recordings: commands, stages and file contracts](docs/source/silo.rst)

## Citation

If you use GIAnT, please cite:

> Xie, M. E., Friedrich, J., Wirsching, E., Shibu, C. J., Seyedolmohadesin, M., Ouellette, N., Wang, T., Svoboda, K., Charles, A. S., & Podgorski, K. (2026). *GIAnT: a Glutamate Imaging Analysis Toolbox*. bioRxiv. https://doi.org/10.64898/2026.08.07.743580

For SLAP2 recordings, please also cite the microscope:

> Xie, M. E., Seyedolmohadesin, M., He, M., Li, L., Hao, Y. A., Flickinger, D., Gibiser, R., King, J., Driessen, K., Park, J., Peene, R. C., Loeffler, H., Nguyen, K., Tom, M., Williford, A., Swapp, J., Tononi, G., Cirelli, C., Lin, M. Z., Kimmel, B. E., Glaser, J., Golub, M. D., Charles, A. S., Svoboda, K., Jaindl, G., & Podgorski, K. (2026). *Measuring neuronal input-output operations in vivo with random access projection microscopy*. bioRxiv. https://doi.org/10.64898/2026.11.05.764682

## Support

**Occasional updates:** no fixed update schedule. Community involvement through issues and pull requests is welcome.

[^documentation]: Current documentation has been generated by large language models (LLMs) from human-verified code.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Template

Generated from [python-templates](https://github.com/AllenNeuralDynamics/python-templates) (`{{ template_type }}` @ `{{ _copier_answers._commit | default('unknown') }}`).
The template version is also recorded in `.copier-answers.yml`. To pull in template changes, run `uvx copier update`.
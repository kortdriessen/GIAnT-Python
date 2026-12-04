SILo for SLAP2 raster recordings
================================

``giant silo`` extracts sources from registered SLAP2 multi-ROI (raster)
recordings as GIAnT-MATLAB's ``SILo.m`` (main 5a0673b) does, and writes the
same files: ``source_extraction/experiment_summary.h5``,
``source_extraction/per_trial_summary.h5`` and the trial table's
``source_extraction`` group, in MATLAB's schema (names, sizes as MATLAB's
``h5read`` sees them, classes, ``/row_major = 0``). MATLAB's algorithm is the
default (moving-median localization, the fitted baseline,
``getActImPeaks`` seeding, the kinetics test). The alternative
``peak_method='wmf'`` seeds sources from the aligned trial images with
MATLAB's whitened matched filter. By default the trials are aligned with
patchwise displacement fields
(``inter_trial_alignment='patchwise'``, an option of GIAnT-MATLAB main whose
default is ``'rigid'``); the solver's fits run to convergence, and by default
the footprint fit holds its variance term at its start (the solver's
default, ``footprint_variance='fixed'``; ``'model'`` is MATLAB's loss);
the seeding's Gaussian fits are local and converged, and a residual peak
that ends within 1.5 pixels of another is rejected (``seed_fit='local'``,
``seed_merge_px=1.5``; ``'matlab'`` and ``0`` are MATLAB's); and the
footprints' support is 5 x 5 pixels (``valid_kernel=5``; ``3`` is
MATLAB's); 200 Hz extraction uses the pooling-conserved exponential-kernel
variance factor (``variance_mode='kernel'``; ``'freshness'`` is MATLAB's),
WLS-projected trace noise accounting for spatial bilinear and short-lag
temporal correlations (``snr_mode='projected'``; ``'diagonal'`` is
MATLAB's), and non-negativity-clamped Keys' bicubic resampling when warping
trial images and 80 Hz F0 baselines across trials
(``warp_interp='cubic_clamped'``; ``'linear'`` is MATLAB's; see
:doc:`variance_and_interpolation`).

.. code-block:: bash

   giant register path/to/trial_table.h5
   giant silo path/to/trial_table.h5 --verbose

or, from Python:

.. code-block:: python

   from giant_python.models.params import SiloExecution, SiloParams
   from giant_python.pipeline.silo import run_silo

   if __name__ == "__main__":
       run_silo(
           "path/to/trial_table.h5",
           SiloParams(),  # the SLAP2 defaults (see Settings)
           SiloExecution(workers=5, solver_workers=4, solver_threads=4),
       )

The worker processes are spawned (a fresh interpreter each, on every
platform, so that their thread counts apply), and a spawned worker imports
the calling script: in a script, call ``run_silo`` under
``if __name__ == "__main__":`` as above.

Settings
--------

:class:`~giant_python.models.params.SiloParams` is the one parameter set of
every stage; its defaults are MATLAB's ``setParams('SILo')`` for SLAP2 with
the modality defaults resolved (``peakth`` 3, ``minKineticScore`` 0.2,
``photonScale`` 25), the footprint fit's variance term is the solver's
default, and
``to_matlab()`` gives the ``params`` struct that the summary and the trial
table record. On the command line a few fields
have their own options (``--peak-th``, ``--min-kinetic-score``,
``--min-source-event-rate``, ``--footprint-variance``, ``--valid-kernel``, ``--localization-baseline``,
``--no-trial-peaks``, ``--activity-channel``); any field can be set with
``--set name=value`` or a JSON file (``--params``).
:class:`~giant_python.models.params.SiloExecution` says how to run (worker
processes and threads, device, precision); it does not change results.

Settings that MATLAB does not have are fields too: ``footprint_variance``
(default: the solver's, now ``'fixed'``), the seeding options below
(defaults: the plan stage's), the baseline (``baseline_source`` and the
settings it sets, below), and ``trial_peaks``. They are added to the saved
``params`` (in camelCase) when they differ from MATLAB's algorithm: a
default run records
``footprintVariance = 'fixed'``, ``seedFit = 'local'`` and
``seedMergePx = 1.5`` (and MATLAB's own fields ``validKernel`` at 5 x 5
and ``interTrialAlignment = 'patchwise'``), and a run with ``--set footprint_variance=model --set seed_fit=matlab --set seed_merge_px=0
--set variance_mode=freshness --set snr_mode=diagonal --set warp_interp=linear
--valid-kernel 3 --alignment rigid`` has MATLAB's fields exactly.

With ``--set peak_method=wmf``, the plan uses GIAnT-MATLAB's
``findSourcesWMF`` when at least four valid trials have imaged activity
pixels. It estimates a source shape and noise autocorrelation from the
aligned activity images, then finds whitened matched-filter maxima above
``wmf_peak_th`` (default 3). Nearby maxima need a dip of ``wmf_dip``
(3) in the full image and of that value divided by √2 in both alternating
trial halves. Residual peaks can add seeds when they reach the larger of
``wmf_deblend_th`` (8) and ``wmf_peak_th`` and reproduce in both halves.
Positive infinity skips the deblending fit.
WMF accepts pixels missing from at most ``nan_thresh`` of valid trials and
excludes somata. With fewer than four imaged valid trials, the plan uses
``getactimpeaks`` and its configured Gaussian seed settings.

Two Gaussian seeding options are not MATLAB's (both on by default since
the user's decision of 2026-11-26):

* ``seed_fit='local'`` runs the Gaussian fits of the seeding and of the
  per-trial peaks locally: each Gaussian only within 10 pixels of where it
  started, every fit to convergence, and a residual peak refitted with the
  peaks within 6 pixels of it rather than with its whole connected region.
  The search is MATLAB's otherwise. On 780125 (5 trials) a path's seeding
  takes about 5-10 s instead of 3-8 minutes, and its sources are closer to
  MATLAB's own than those of the port of MATLAB's capped fit (path 1: 300
  sources, 282 on MATLAB's pixel, against 261 and 249; MATLAB has 296).
* ``seed_merge_px=1.5`` rejects a residual peak whose fit ends within
  1.5 pixels of another peak. An activity image's peak is narrower than a
  pixel; a source between pixels is otherwise fitted as two or three peaks
  less than a pixel apart, and each becomes a source. On injected ground
  truth (GFP and 780125 copies) this removes the duplicate sources (a
  quarter to a third of the sources); every injected source that had a
  seed within 2 px keeps one, but with elongated or wide injected
  footprints 3 of 60 end 1-2 px from the truth instead of within 1 px.

Either one reruns the localization and plan stages of outputs made before
these options existed (with MATLAB's fit); ``seed_fit='matlab'`` with
``seed_merge_px=0`` keeps those current. The ported function
:func:`~giant_python.extraction.raster.peaks.get_act_im_peaks`, and the
standalone per-trial localization, keep MATLAB's fit as their own default.

Seed thresholds for dim sources
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MATLAB's seed threshold counts in robust SDs of the combined activity
image itself (``peak_th``), so it rises with the number of pixels that
carry real activity. GIAnT-Python#51 added options for seeding more of the
dim sources; none is MATLAB's. Since 2026-11-28 the network baseline
seeds at MATLAB's threshold 3 (it was 8) with the evidence test
``min_source_event_rate`` 2 for the sources seeded below ``peak_th`` + 2
(``evidence_margin``; below); ``--peak-th 8 --min-source-event-rate 0``
gives the earlier defaults. With the moving
median (MATLAB's SILo) the evidence test is off, and the other options
are off with either baseline:

* ``seed_acceptance='null'`` sets the plan's threshold from the null of
  the combined image instead: each trial's bootstrap null image (the noise
  movie the localization already draws, calibrated as the trial's image;
  kept in the localization files with ``localization_keep_null``, which
  this turns on) is combined as the data (aligned, averaged, scaled, its
  5 x 5 median subtracted), and the threshold's centre and scale are that
  null's median and robust SD, its level where the null's candidates
  exceed it ``seed_false_per_field`` times per path (an exponential tail
  fitted to the null's 50 largest candidates per path where it has fewer;
  :func:`~giant_python.extraction.raster.seeding.null_threshold`).
  ``peak_th`` then sets only the per-trial peaks. It needs
  ``localization_null='bootstrap'`` (the network baseline's default).
  ``seed_acceptance='null_sd'`` keeps only that null's scale: ``peak_th``
  counts in robust SDs of the combined null, no tail is extrapolated.
* ``seed_amplitude_rule='pixel'`` changes the seeding's final test of each
  fitted peak. MATLAB's (``'matlab'``) requires the fitted Gaussian's mean
  over a 2 x 2 pixel square to reach the threshold, which drops sharp
  peaks (the activity image's peaks are narrower than a pixel) whose own
  pixel is well above it; ``'pixel'`` requires the Gaussian's value on the
  pixel its centre falls in.
* ``min_source_snr`` and ``min_source_event_rate`` add an evidence test
  to the kinetics test after extraction: a source whose SNR (the solver's:
  the SD of its denoised activity over its noise, averaged over trials) is
  below ``min_source_snr``, or whose trace has fewer than
  ``min_source_event_rate`` events of the kinetics test per minute (over
  the minutes of its frames that were not discarded), is removed with the
  sources the kinetics test rejects (``sources/rejected/weak`` marks them
  in the summary, ``rejected/SNR`` and ``rejected/event_rate`` hold their
  values). It is meant for permissive seeding (a lower ``peak_th``): the
  kinetics test cannot judge a source with fewer than 5 events and keeps
  it. The criterion is a rate, not a count: false sources on the GFP
  control (2.35 minutes) have 0-7 events, so a fixed count would pass them
  in a long recording. The test judges only the sources seeded below
  ``peak_th + evidence_margin`` robust SDs (default margin 2; None judges
  every source): a source's seed height is the second-largest value of the
  3 x 3 neighbourhood of its pixel in the combined image, in the robust
  SDs the threshold counts
  (:func:`~giant_python.extraction.raster.seeding.seed_heights`); stronger
  seeds are kept whatever their evidence. With the null seed thresholds or
  ``peak_method='wmf'``, the test judges every source, including on a path
  that used the four-trial fallback. ``min_source_event_rate`` is 2
  by default with the network baseline (0, off, with the moving median);
  ``min_source_snr`` is off with both.

The bootstrap null holds the photon noise of each trial's model only: on
the GFP control (no activity, registered with older code) the calibrated
activity images of bright pixels are wider than their null (about twice,
in the upper tail; 5 false seeds per path where ``seed_false_per_field``
promised 1e-6), so the promised false seeds are a lower bound and GFP data
are the reference for the false-source rate. With kept null images each
trial-path draws its null movies from its own seed, so that the trials'
nulls are independent.

Evaluated on injected dim-source ground truth (GFP session 847983, 2.35
minutes) and on three recordings (180 s each; GIAnT-Python#58 and #51):
with the network baseline, threshold 3 and 2 events per minute below
height 5 find isolated sources at 0.28 x the standard event sizes in all
cases (62% at threshold 8) and dim neighbours of bright sources at 0.28 /
0.5 x in 42% / 75% (0% / 50%), at 5 false sources per path on the GFP
control (none at threshold 8; 22 at threshold 3 without the evidence
test, 3 without the exemption). On the recordings they keep 2.1-3.0 times
the sources of threshold 8 (the rule removes none of those), at 1.6-3.0
times the extraction CPU. Without the exemption of strong seeds the rate
would remove 10 / 3 of threshold 8's sources on the dense recording
(780125), whose events their new neighbours share; the exemption keeps
about 6 more seeds per path beside bright injected sources on the dim
copy.
The null modes behaved like a lower ``peak_th``, since the image's robust
SD was 1.0-1.7 times its null's on every set. Dim sources 2-4 pixels from
a much brighter one mostly have no maximum of their own in the activity
image, and no threshold seeds them.

Footprint support
~~~~~~~~~~~~~~~~~

A footprint is the solver's ``hfilter`` (a Gaussian of 0.9 ``sigma_px``)
blurring a nonnegative image that may be nonzero only on the
``valid_kernel`` x ``valid_kernel`` pixels around the source (MATLAB's
``validKernel``, which MATLAB hard-codes as 3 x 3). Its width therefore
lies between 1.20 and 1.56 px with 3 at ``sigma_px`` 1.33, and up to
2.33 px with 5. ``valid_kernel`` (``--valid-kernel``, odd) is one setting
for the whole run: it sets the plan's grouping zones (sources whose disks
of radius ``ceil(1.5 sigma_px + (valid_kernel - 1) / 2)``, 3 px with 3
and 4 px with 5, touch are solved together) and the solver's support
together. The default is 5 (decision 11 of the SILo port): MATLAB's
3 x 3 cannot represent footprints wider than about 1.56 px. On injected
ground truth (GFP and 780125 copies, close pairs) 5 x 5 halves the width
error of wide and elongated footprints and has 3-9% fewer false events;
on typical footprints it finds slightly fewer of the smallest events (a
1-2% share, about half of it chance detections) and sizes events about 1%
larger; close pairs, traces and F0 are unchanged; the solve stage takes
about 6-10% more CPU. It is a Python setting only: 3 is the setting to
compare with MATLAB, and the saved ``params`` struct records
``validKernel`` at the run's size. A changed value redoes the plan and the stages after it (so
outputs made with 3 before the default changed are redone); the stages
after the plan refuse a plan or container made with another value.

dF/F and the footprint's support
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A source's traces (``dF_ls``, ``dF_denoised``, ``events``) are in
footprint units: its footprint ``h`` sums to 1, so a trace is the source's
activity summed over its footprint. ``F0`` is the baseline ``B`` projected
onto the footprint, ``(h . B) / (h . h)``, so ``dF / F0`` is
``sum(h dF_px) / sum(h B)``, the pixels' dF/F weighted by the footprint
and the baseline. Those weights reach as far as the footprint does: on a
flat baseline ``F0`` is the baseline per pixel times the footprint's
effective area ``1 / sum(h^2)``. The wider footprints of the 5 x 5 support
raise ``F0`` by 12-24% on real recordings and the events, which gain the
footprint's tails, by 7-11%, so ``dF / F0`` reads 5-8% lower than with
3 x 3 (2-3% on the narrow injected sources of the GFP copy): a change of
definition, not of the data.

``F0_core`` (``sources/temporal/F0_core``, beside ``F0``; not in
GIAnT-MATLAB's schema) is the baseline of the source's core, the 3 x 3
pixels ``C`` around its footprint's peak pixel in each trial, in the same
footprint units: ``sum_C B / sum_C h``. ``dF / F0_core`` is
``sum_C (h dF) / sum_C B``: the flux of the source's activity in its core
over the baseline there, which is the dF/F that a 3 x 3 region of interest
centred on the source reads of the source's own activity. As long as the
footprint has the right shape in its core, it does not depend on how far
the footprint reaches. It divides any of the traces (``dF_ls / F0_core``,
``dF_denoised / F0_core``) and is about 1.3-1.4 times ``dF / F0`` with
5 x 5 footprints.

The median over sources of the ratio 5 x 5 / 3 x 3 of each source's dF/F
(GIAnT-Python#50; network baseline ``s6_ft`` or the fitted one, "median";
the Code Ocean pairs also changed from rigid to patchwise alignment):

.. list-table::
   :header-rows: 1
   :widths: 52 16 16

   * - runs
     - ``dF / F0``
     - ``dF / F0_core``
   * - GFP copy, 120 injected sources, network / median
     - 0.98 / 0.97
     - 1.00 / 1.00
   * - close pairs (1-6 px), network
     - 0.98
     - 1.00
   * - 780125 copy, real sources, network / median
     - 0.93 / 0.93
     - 0.99 / 1.01
   * - the same, injected sources
     - 0.97 / 0.95
     - 1.00 / 1.00
   * - 878030, 885233, 780125 (Code Ocean), network
     - 0.95, 0.95, 0.94
     - 1.00, 1.00, 1.02
   * - the same, median
     - 0.95, 0.96, 0.93
     - 1.03, 1.01, 1.02

The other candidates were the peak pixel alone (1-3.5% high with 5 x 5),
the 21 pixels within 2.25 px of the
peak (up to 5% high) and the pixels where the footprint is at least half its
peak (1-3% low, noisier, and its area follows the footprint's width). The
3 x 3 core came closest to 1 (on the third of the 780125 copy's real
sources with the lowest SNR it reads 3% low, ``dF / F0`` 8%); its F0
varies across trials about as much as ``F0`` does, and the peak pixel's
20-30% more than the core's. Against injected ground truth (the true footprint and the true
baseline at each injected event's peak frame) every definition reads its
own true value within a few percent for events of twice the standard size
and more, with either support.

Like any dF/F of a region of interest it depends on the point spread and
the pixel grid (a source centred between pixels has a lower peak pixel).
A close neighbour's activity is in its own trace, but its resting
fluorescence is in the baseline of the core, as in ``F0``. Where the
baseline takes up some of a source's activity (the network's baseline at
sources closer than about 2 px), a small region is hit harder than the
whole footprint: on 1 px pairs the core's dF/F reads 0.63 of the truth and
``dF / F0`` 0.80. Results files written before ``F0_core`` existed have
none, and summaries collected from them leave it out; solving such a run
again adds it (remove its results files, ``<work>/results``, and run it
again: the stages before the solve are current and are not redone).

The F0 network's baseline
-------------------------

``baseline_source='network'`` (``--baseline network``) localizes and
extracts with the baselines of the F0 network (slap2-F0-network,
``slap2-f0 predict-registered``: one ``<trial>_BASELINE-80Hz.h5`` per
registered trial-path, on its registered 80 Hz frame, in movie counts)
instead of MATLAB's moving median and baseline fit. The current checkpoint,
``s8_ft`` (https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s8_ft),
and the earlier ``s7_ft`` and ``s6_ft``
(https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s7_ft)
are public; ``slap2-f0 checkpoint s8_ft`` downloads one once, checks its
SHA-256 and prints its path (``s8_ft`` reads each trial's
``<stem>_REGSTATS-80Hz.h5``, written by ``giant register`` or
``giant reg-stats``; ``s7_ft`` needs only the movie and alignment file).
All three are built for SLAP2 multi-ROI recordings of iGluSnFR4f at 80 Hz
with a blind window of 8 frames on each side (``gap`` 8: the baseline at
frame t never sees frames t - 8 to t + 8, 212.5 ms, at the pixel and at
the pixels within 4 rows and columns, ``box_radius`` 4); with a slower
indicator the events outlast the window and leak into the baseline
(slap2-F0-network#32). It is the default when the baselines are given:

.. code-block:: bash

   # baselines made beforehand (e.g. a GPU step of a pipeline)
   giant silo path/to/trial_table.h5 --baseline-dir path/to/baselines
   # or predicted here for the trial-paths without one (needs slap2-f0;
   # passes --sd and --fast automatically)
   giant silo path/to/trial_table.h5 --f0-ckpt "$(slap2-f0 checkpoint s8_ft)"
   # or predicted separately first (e.g. with --prefetch 2), then SILo
   slap2-f0 predict-registered path/to/motion_correction --ckpt s8_ft \
       --out path/to/baselines --sd --fast --prefetch 2 --channel 1
   giant silo path/to/trial_table.h5 --baseline-dir path/to/baselines

``--f0-ckpt`` runs ``slap2-f0 predict-registered`` (found on the PATH, or
``--f0-command``) once for every trial-path without a baseline file,
with ``--sd``, ``--fast`` and the run's ``activity_channel``,
``nan_thresh``, ``motion_thresh`` and ``discard_initial_s``, on the GPU
(``--f0-device cpu`` works, many times slower), into ``--baseline-dir`` or
``<work-dir>/baselines``. ``--fast`` streams each trial in bounded chunks
(about three times faster, with the same baselines to float16 rounding);
giving ``--f0-out-frames 512`` instead uses fixed-size tiles (for example
on an 8 GB display GPU when running the tiled engine).
GIAnT-Python does not import slap2-f0. Beside each file it predicts it
writes a record (``<trial>_BASELINE-80Hz.json``: those settings, the movie,
alignment and baseline files, the checkpoint's SHA-256 at prediction
time); a baseline whose record does not fit the run, or that another
checkpoint (by its SHA-256) made, is refused, and the
summary takes the checkpoint's identity from the record. Files made
elsewhere (without a record) are used as they are; slap2-f0 records only
the checkpoint's path and step in them. The record identifies files by
name, size and modification time, so a copied file does not match it.
A prediction step that runs elsewhere (slap2-F0-network's Code Ocean
``predict_registered`` mode) writes the same record with each file's
SHA-256 as well (``predict_baselines(..., digests=True)``); a copy whose
content has the recorded SHA-256 is then accepted, for example baselines
and registration attached as data assets.

``baseline_source`` sets the defaults of the settings that go with the
baseline; any of them can still be set:

============================  ===============  ======================
setting                       ``'median'``     ``'network'``
============================  ===============  ======================
``localization_baseline``     ``'median'``     ``'network'``
``localization_surround``     True             False
``localization_null``         ``'none'``       ``'bootstrap'``
``peak_th``                   3                3
``min_source_event_rate``     0                2
``baseline_mode``             ``'fit'`` (R0)   ``'gain'`` (N1)
============================  ===============  ======================

The localization settings are those recommended for the network's baseline
(slap2-F0-network#6: no surround, the bootstrap null, the variance floor
kept). The seed threshold was 8 there; since 2026-11-28 it is 3, as with
the moving median, with the evidence test ``min_source_event_rate`` 2
for the sources seeded below ``peak_th`` + 2 (above, "Seed thresholds for
dim sources"). ``baseline_mode`` is the
solver's: 'gain' holds the
network's baseline times one gain per pixel, fitted once after the first
activity fit (N1 of the SILo port's baseline test, within its tolerances
of refitting MATLAB's baseline model starting from the network's, at
fewer parameters); 'fixed' holds it as it is (N0), 'fit_from' refits it
(N3), 'fit' is MATLAB's own fit.

``prepare`` (and the streaming run) maps each trial's baseline onto the
selected pixels: bilinear at the pixels' positions in the trial's
registered frame (the across-trial map the data are read through), divided
by ``photonScale``, kept at the registration's frames in the container's
``/baseline``; each subproblem's baseline is interpolated from it to the
extraction's frames (:mod:`~giant_python.extraction.raster.baseline_map`).
Pixels without a network value start from MATLAB's ``splitFreq`` baseline.
A container's settings hash covers its baseline file, so new baselines
redo the containers made from them. ``experiment_summary.h5`` records
``baseline_source``, ``baseline_mode`` and, per trial-path, the baseline
file and the checkpoint that extraction used (``network_baseline``, JSON)
and that localization used (``localization_network_baseline``); the ``params``
struct records the settings that differ from MATLAB's.

The staged commands take the same settings as ``giant silo``. Those that
read the baselines (``silo-localize``, which also takes ``--f0-ckpt``,
and ``silo-prepare``) default to the network with ``--baseline-dir``; the
others (``silo-plan``, ``silo-dispatch``, ``silo-collect``) need
``--baseline network`` (or the same ``--params``). Each stage refuses files
made with another baseline than its settings say.

Spots of several sources
------------------------

SILo can give one spot of the activity image several sources. Whether they
are several synapses, one synapse cut in two, or one extended object cannot
be read from the activity image, so every run annotates its spots
(:mod:`giant_python.pipeline.silo_spots`, after the summaries are written;
``giant silo-spots TABLE`` annotates an existing summary again). The
annotation does not change the sources or their traces: SILo keeps every
source, since together they fit the movie, and an analysis that counts
synapses or wants one trace per object can merge a spot's sources
afterwards.

**Spots and labels.** Kept sources whose centroids lie within
``spot_link_px`` (2.5 px) form a spot (single linkage). Each spot gets one
label (:data:`giant_python.extraction.raster.spots.LABELS`), in this order:

* ``single``: one source;
* ``close_pair``: the spot's single events form separate clusters: sources
  about 2 px apart or more that fire independently;
* ``merge``: one source cut in two: the sources' event trains (SILo's
  events, smoothed over 3 frames) correlate at ``spot_split_corr`` (0.3) or
  more, or the single events form one cloud no wider than a point source's
  (intrinsic SD up to ``spot_compact_px``, 0.45 px);
* ``continuum``: one cloud of single events, wider than a point source's,
  although the test had at least ``spot_min_power`` (0.8) to see the
  sources as separate points: one object whose events occur at varying
  positions (for example over a spine head or a stretch of dendrite), or
  sources less than about 1.5 px apart, which no test here separates from
  a continuum;
* ``undecided``: fewer than ``spot_min_events`` (15) strong events, or too
  little power.

**The event test** (``spot_event_test``). For each multi-source spot, in
every trial: the registered 80 Hz movie minus the baseline (the network's,
or a running median of the pixels over ``baseline_window_s`` with the
moving median), with SILo's motion discards; events are peaks of the spot's
Gaussian-weighted two-frame trace at least ``spot_min_snr`` (6) robust SDs
high, at least 3 frames apart. Each event's image (the mean of its two
frames) is fitted with a Gaussian of fixed width (1.4 px) and a constant,
weighted by each pixel's noise, and its position mapped to the canvas
through the trial's across-trial map. A mixture of Gaussians is fitted to
the positions of the events within the spot (its sources' extent plus
1.5 px), each with its own error covariance (extreme deconvolution, Bovy
et al. 2011) plus a broad component for mislocalized events; the number of
components ``K`` (1-3) is chosen by BIC. The error of an event's position is
modelled as ``(0.60 x the fit's standard error)^2 + 0.40^2`` px^2 per axis,
calibrated on injected point sources. The power is the share of simulated
event sets (the spot's own event count, errors and outlier share, events
drawn from point sources at the spot's source positions) for which the
same fit finds ``K >= 2``.

**Outputs** (``experiment_summary.h5``, per path; sizes as MATLAB's
``size()``, which h5py shows reversed in this column-major file):
``sources/spatial/spot_id`` (kept sources x 1: each kept source's spot,
one-based) and ``sources/spots/`` (spots x 1 each) with
``label`` (an index into the group's ``labels`` attribute), ``n_sources``,
``event_corr``, ``n_events``, ``K``, ``power``, ``cloud_major_px``,
``cloud_minor_px`` (the one-component fit's intrinsic SDs), ``center_row``
and ``center_col`` (zero-based canvas), and the settings (attribute
``settings``). :func:`giant_python.pipeline.silo_spots.read_spots` reads
them, and ``ExperimentSummary.from_h5`` reads them into ``PathSummary.spots``
and each ``Source.spot_id``. The event test reads each trial's movie at the spots' pixels once
and runs the trials, then the spots' power simulations, in ``workers``
processes (the labels do not depend on their number): 65 s for a dense
180 s recording (780125, 2 paths, 94 multi-source spots) with 6 workers,
249 s with one.

**Analyses behind it** (GIAnT-Python#51, 2026-11-28). The question came from
large spots with several sources (for example 878030 path 1, three sources
1.7-2.0 px apart): are the events' positions clustered at sites, or a
continuum?

* Ground truth, injected into the GFP control 847983 (5 trials, 2 paths,
  three event-size scales). The dim-source set has point sources and pairs
  (a dim source 2-4 px from a three times brighter one). The extended set
  has, per path, three units of each kind and scale: point sources; wide
  sources (Gaussian footprint of 2 px, every event the same); continua (12
  point sources spread uniformly over a disk of radius 1 or 1.5 px, each
  keeping 1/12 of its events, so that the unit fires like one source but
  each event elsewhere); and independent equal pairs 1.5 and 2 px apart.
* SILo at the network defaults gives wide sources one source (5-6 of 6 per
  scale), but splits continua into 2-3 sources about as often as 1.5 px
  pairs (at 1 x, radius 1.5 px: 4 of 6). The splitting follows the
  events' varying positions, not the spot's size.
* The event test (SNR >= 6) gave one component in all 31 injected single
  sources (and in 2 of 2 that SILo had split); it resolved 2 px pairs in 10
  of 11 at the larger scales, and found one component in every continuum,
  also where its power was 0.93-1.00. It does not separate 1.5 px pairs from
  continua.
* Event-train correlation is 0.3-0.76 for one source cut in two and
  0.03-0.17 for continua and pairs. Re-solving a group of sources as one
  source and comparing the fits (the solver's chi-square) always favours
  the split, by 10-30 per extra parameter (extra footprints absorb misfit as
  well as a second source), with overlapping values for one source cut in
  two, continua and pairs: not a usable merge rule.
* The annotation itself on the extended set's multi-source spots (5
  trials, 2.3 minutes): every ``close_pair`` is an injected pair (7 of 7;
  2 px pairs: 6 of 15, the rest ``undecided``); ``merge``: 4 of 5 are one
  source cut in two (point and wide sources), one a 1.5 px pair;
  ``continuum``: 1, a continuum; most continua stay ``undecided`` (10 of
  11). With 15-75 strong events per spot the power to see sources 1.5-2 px
  apart as separate points is mostly low, so short recordings leave most
  multi-source spots undecided; longer recordings have more events. Separate
  clusters must lower the BIC by at least 6 (strong evidence; injected single
  sources and continua never came below +6, and a spot with a smaller gain
  is not called a close pair).
* Real recordings (878030, 885233, 180 s, network baseline, threshold 3):
  none of 28 multi-source spots with enough strong events had separate
  clusters; the six where the test had power 0.83-0.97 have one cloud of
  0.4-0.9 px (single-source spots: 0.41-0.48 px) and event-train correlation
  0.12-0.22, as the injected continua; a few two-source spots are as
  compact as one source.

Limits: only multi-source spots with at least 15 strong events can be
decided (6 of 37 in those recordings were also powered); sources less than
about 1.5 px apart count as a continuum; the error model is calibrated on
the GFP control, whose registration noise may be lower than a recording
with activity; the annotation of spots linked over long chains of sources
(dense dendrites) describes the whole chain.

Stages
------

``giant silo`` runs these stages on one machine; each also runs on its own,
for any subset of its units, so that a pipeline can scatter them:

=====================  ==========  =======================================
command                unit        writes (under the work folder)
=====================  ==========  =======================================
``silo-localize``      trial-path  ``localize/path<d>_trial<tttt>.h5``
``silo-plan``          path        ``plan/path<d>.h5``
``silo-prepare``       trial-path  ``containers/path<d>_trial<tttt>.h5``
``silo-dispatch``      session     ``jobs/job_<jjjj>.json``
``silo-solve JOB``     job         ``results/path<d>_trial<tttt>[_s..].h5``
``silo-collect``       session     the summaries, the trial table's fields
=====================  ==========  =======================================

The work folder is ``<savedr>/source_extraction/silo`` unless
``--work-dir`` says otherwise; ``--moco-dir``, ``--data-dir``,
``--out-dir`` and ``--annotations`` override the other folders.
``--paths`` and ``--trials`` (one-based, e.g. ``1-10,12``) choose the units
of ``silo-localize`` and ``silo-prepare``, ``--paths`` those of
``silo-plan``.

Every output records a settings hash: the stage's settings
(``SiloParams.stage_settings``) and the identity of its inputs (the
localization files' hashes for a plan, the plan's for a container, the
container's and the subproblem range for a results file). A unit whose
output exists with the same hash is skipped, so a run that stopped can be
started again; ``--overwrite`` redoes it.

**localize**: per trial-path, the registered 80 Hz movie is localized
(``loadAndProcessTrialAsync``, ``localizeSources_vIM``). The file holds the
trial's mean image, activity image, the image its peaks are fitted in, the
discarded frames, and the trial's own peaks. The peaks
(``getActImPeaks`` per trial) feed only the per-trial summary's
``per_trial_act_im_peaks``; ``giant silo`` fits them in the background while
the other stages run. With ``--alignment patchwise`` the file also holds
the mean images of two halves of the trial's frames (alternating 0.5 s
blocks, ``trialHalves``), which the patchwise alignment weights its
patches with; files without them are localized again for such a run.

**plan**: per path, the trials are aligned, the combined activity image is
seeded, pixels are selected and sources grouped into subproblems
(:func:`~giant_python.extraction.raster.plan.plan_path`). The alignment
(``--alignment``, ``SiloParams.inter_trial_alignment``, MATLAB's
``interTrialAlignment``) is a rigid shift per trial, refined for the valid
trials as GIAnT-MATLAB main does:

* ``rigid``: the shift;
* ``affine``: an affine map per trial, fitted groupwise to the mean of the
  warped trials (``alignTrialsAffine``);
* ``patchwise``: a smooth displacement field per trial, set by its values
  at the centres of patches of about ``--align-patch-px`` (1500) imaged
  pixels on top of the field's plane, fitted groupwise with robust weights;
  a patch's bend is kept only as far as it exceeds its noise, measured
  between the two halves of each trial (``alignTrialsPatchwise``). The
  default.

With ``--workers 1`` the plan stage runs in the calling process and starts
no child processes. With more, ``giant silo`` plans each path in a process
of its own; ``silo-plan`` plans several paths in a pool of up to
``--workers`` processes (so with fewer workers than paths a process plans
more than one path) and a single path in the calling process (a Python
call of ``silo.plan`` for a single path starts the refit processes below
only with ``workers_from_here=True``, which ``giant silo-plan`` sets). The
patchwise alignment then refits each round's trials, and the halves', in
up to 8 more processes per path (at most one per 4 trials), each holding a
copy of the field matrix (fit pixels x patches). They start only when they
compute with the number of BLAS threads the planning process uses (read
from its loaded OpenBLAS; else the trials are refit in the planning
process, as they are, with a warning, when the processes cannot be
started), so the plan is the same bit for bit. The planning processes and the refit processes let their idle
OpenBLAS threads sleep (``OPENBLAS_THREAD_TIMEOUT=4``), which changes no
result; for a plan in the calling process, set it in the environment.

A registered image covers the bounding box of the imaged ROIs, so its
start on the raster (``slap2/cropRow``, ``slap2/cropCol`` of the alignment
file) moves when ROIs are added or deleted between the acquisitions of a
session, and the same tissue then sits elsewhere in the later trials'
images. The trials are therefore placed by their start, relative to the
earliest of the path, for the template and the rigid alignment; when they
image different areas (an offset, or images of different sizes), both use
only the pixels that at least 90% of the kept trials imaged, so that areas
imaged in some trials only do not set the shifts. The offset is part of
each trial's map, and ``frame_info/trial_frame_offset`` (trials x 2, rows
and columns) records it when it is not zero; the motion records leave it
out, so that they do not jump where the ROIs changed. Sessions whose
trials all start at the same place run as before.

Trials that are aligned but not valid keep their shift. Every per-trial
image, the extraction's sampling of each trial (each selected pixel at its
own mapped position), the network baseline's mapping, the user ROIs (masks
and geometry, through the annotation trial's full map) and the per-trial
peaks (through the map's inverse) use the maps; the summaries hold
``frame_info/trial_alignment_affine`` and, for ``patchwise``,
``frame_info/trial_alignment_displacement``. The motion records add each
trial's displacement at the canvas centre. Soma ROIs of
``annotations.h5`` mask the seeding; the user ROIs, moved into the
consensus frame, are stored with the plan. ``--seeds FILE`` uses given
seeds instead of the seeding (``/Path<n>/seeds`` ``(n, 4)`` ``[amplitude,
row, col, sigma]``, root attribute ``index_base`` 0 or 1; MATLAB's
``thetaf`` is one-based), for parity runs with MATLAB.

**prepare**: per valid trial-path, the raw data are read at the selected
pixels at 200 Hz (``loadTrial``) and written with the subproblems as a
container (:mod:`giant_python.extraction.raster.container`). A trial in
which no selected pixel has a sample gets a ``.skip.json`` marker instead
(MATLAB has no such case handled).

By default each selected pixel of the consensus frame is read at its own
position in the trial through the across-trial map. With an affine or
patchwise map every pixel then has its own sub-pixel position, so every
frame goes through the loader's general bilinear interpolation, and the
interpolation's blur differs slightly from pixel to pixel.
Solving each trial on its own pixel grid instead (the trial grid,
``solve_grid='trial'``: each subproblem moved into the trial by one
whole-pixel shift and read through the loader's fast path, its footprints
mapped back to the consensus frame) was built
and measured for GIAnT-Python#52, and removed: on 32 cores the loads took
no less time (the interpolation runs in parallel within a load), sources
and traces were the same, but the per-trial position jitter rose by 0.02
to 0.14 px and the footprints mapped back were smoothed (7-8 % lower at
the peak pixel). The footprint fit stays about half anchored to its
source's whole pixel, so a sub-pixel position that the map changes from
trial to trial moves the fitted position; on the consensus grid that
position is the same in every trial. The code is in the history of pull
request #57 (last in commit 36ed58f).

**dispatch**: the session's subproblems, in path, trial and subproblem
order, are cut into ``--machines`` contiguous parts of about equal
estimated work (pixels x frames x (sources + 1)); each part is a job file
naming ranges of subproblems of the containers it touches.

**solve**: a job needs nothing but its job file and the containers it
names. Each subproblem is solved on its own, so results do not depend on
how the work was split (with the same threads per process, precision and
device). ``--containers`` and ``--results`` say where the containers are and
where the results go.

**collect**: the kinetics test (``rejectFastSources``) is run on each
trial's activity-channel least-squares traces, read from its results files
without assembling the trial (placed, scaled and blanked as the assembly
does; the files are checked as the assembly checks them, with the same
errors); the summaries first read each trial's sizes the same way, then
assemble the trials one at a time (``assembleResults``, ``processResult``)
as they write them; last the trial table's fields are written.

``giant silo`` streams as MATLAB does: per path, each valid trial is loaded
while the previous trial's subproblems are solved in a pool of
``--solver-workers`` processes of ``--solver-threads`` threads. It writes the
same results files as the staged run (and containers only with
``--save-subproblems DIR``), and ends with the collect stage.

Loading a trial usually takes longer than solving the previous one, so the
loader sets the pace. ``--load-workers N`` (``SiloExecution.load_workers``,
default 4; 1 loads each trial while the previous one is solved, as MATLAB)
loads up to N trials of a path at once, in threads of the main
process, ahead of the solver; ``--load-memory-gb`` caps the data of the
trials loaded and not yet handed to the solver (estimated from the bytes
per line of the trials loaded so far; a trial holds about
``(channels + 1) * pixels * frames * 4`` bytes, twice while its subproblems
are cut out). The loads and the results are the same as with one worker.

Prepare and solve in several processes of one machine
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The streamed run uses a many-core workstation poorly: one process loads
every trial and reads, hands out and writes every trial's subproblems, so
most cores wait for it. Two options run the two stages as pools of
processes instead; the files they write are the same (see below):

* ``giant silo-prepare --prepare-workers N``
  (``SiloExecution.prepare_workers``): N processes each load one trial at
  a time and write its container. Each reads the path's plan (without its
  per-trial image stacks) and the recording's layout once, and loads with
  up to 4 threads.
* ``giant silo-solve JOB --trial-workers M``
  (``SiloExecution.trial_workers``): M processes each read one container,
  solve its subproblems one after another with ``--solver-threads``
  threads and write its results file. ``--solver-workers`` is not used
  then. ``giant silo-dispatch --machines 1`` writes the one job file that
  names every container.
* ``giant silo --prepare-workers N --trial-workers M`` does both in one
  call, after localization and planning: a container goes to a solver
  process as soon as it is written and is removed once its results file
  exists (``--save-subproblems DIR`` keeps the containers in ``DIR``). An
  option left out takes the other's value. At most N + 2 M trial-paths are
  between the start of their preparation and their results, so few
  containers wait on disk. A run that stopped is taken up again like any
  other: trial-paths with a current results file are neither prepared nor
  solved again.

The streamed run stays the default. The results do not depend on which
way a session was run, as long as the solver processes have the same
number of threads (``--solver-threads``, default 4): the solver's sums
depend on its thread count in the last digits, and in a few percent of
trials single events near the detection threshold then differ. One kind of
dataset agrees to about 1e-15 relative rather than bit for bit: the
SVD-denoised traces of user ROIs (``trial/roi_fsvd``, ``user_rois/Fsvd``).
Their last bits depend on the number of BLAS threads of the process that
loads the trial (all cores in the streamed run, up to 4 in a prepare
process), as they already do between machines with different core counts.

What to expect, measured on one workstation (64 cores, 128 threads, 498 GB
of memory), every run alone on the machine with its inputs out of the file
cache, each compared file by file with the streamed run:

* The whole of ``giant silo`` (localization, plan, extraction, collect) on
  24 trial-paths of 0.17 megapixel: 175 s streamed, 128 s with 12 prepare
  and 12 trial workers (peak memory 18 GB and 37 GB). On 36 trial-paths of
  0.46 megapixel with user ROIs: 1,278 s streamed, 595 s with 12 prepare and
  18 trial workers (53 GB and 118 GB).
* The extraction of 87 trial-paths of a 202-trial session: 14.6 s per
  trial-path streamed (one loader, three solver workers); 4.4 s per
  trial-path with 8 prepare and 20 trial workers (382 s, 101 GB). More
  workers gave nothing: 16 and 20 took 399 s (115 GB), 12 and 24 took 383 s
  (119 GB).
* The stages alone on those 87 trial-paths: ``silo-prepare`` with 8, 16
  and 24 workers took 201 s, 155 s and 144 s (80, 95 and 107 GB);
  ``silo-solve`` with 12, 20 and 28 trial workers took 371 s, 280 s and
  275 s (58, 72 and 88 GB); the default ``silo-solve`` (one process, three
  solver workers) needs 13.6 s per trial-path.
* That whole session in one call (202 trials, two paths, 389 trial-paths;
  ``--workers 32 --prepare-workers 8 --trial-workers 20``): 40 minutes
  (localization 4.3, plan 2.6, extraction 25.1, collect 8.0), 3.9 s per
  trial-path in the extraction. The job's memory peak was 222 GB, counted
  with the file cache it filled.

On that machine the solver is limited by memory traffic rather than by
cores, so beyond about 20 trial workers (of 4 threads) and about 16 prepare
workers nothing is gained, and the two stages running at once share that
limit: 8 prepare workers with 20 trial workers is a good start. Memory:
every prepare process holds one loaded trial (4 to 10 GB each on that
session) and every solver process one container (3 to 5 GB each); a worker
that the system kills for lack of memory stops the run with a message
that says so. On a machine with less memory, start with fewer workers.

File contracts
--------------

All stage files are HDF5 (row-major, zero-based indices, images in MATLAB's
row and column orientation) or JSON; each has ``format`` and
``format_version`` attributes.

* Localization file
  (:mod:`giant_python.extraction.raster.stage_files`): ``mean_im``
  ``(rows, cols, channels)``, ``act_im``, ``summary``, ``discard``, ``peaks``
  ``(n, 4)`` when fitted, ``half_ims`` ``(2, rows, cols, channels)`` for a
  patchwise alignment; attributes ``settings_hash``, ``movie``, ``path``,
  ``trial``, ``align_hz``, ``num_channels``, ``peaks_fitted``,
  ``half_ims``.
* Plan file (:func:`~giant_python.extraction.raster.plan.write_plan`), plus
  ``/user_rois`` (``labels`` JSON attribute, ``masks`` (rois, rows, cols))
  and the attributes ``settings_hash``, ``path``, ``z_depth``.
* Container (:mod:`giant_python.extraction.raster.container`).
* Job file (:mod:`giant_python.pipeline.silo_solve`): JSON with the
  ``SiloParams``, the solver's device, precision and batch size, and items
  ``{container, container_hash, span: [first, stop), results, work}``.
* Results file (:mod:`giant_python.extraction.raster.results`): the
  solver's outputs per subproblem in normalized units (footprints, events,
  least squares, F0, SNR, each fit's iterations) and the trial's record
  (frame lines, discards, global and user-ROI traces).

Differences from MATLAB
-----------------------

* Every summary holds the spot annotation (``sources/spots``, above); MATLAB
  has none.
* The iterative fits run to convergence (MATLAB's fmincon stops at
  iteration caps), and the footprint fit holds its variance at its start
  by default; see :mod:`giant_python.extraction.raster.solver`.
* The Gaussian seed fit does not reproduce MATLAB's seeds, which are where
  MATLAB's ``lsqcurvefit`` stops at its evaluation limit; parity runs pass
  MATLAB's seeds (``--seeds``). The capped fit's result also depends on the
  number of BLAS threads (on 780125 path 1: 262 seeds with the pipeline's
  threads, 280 with one); ``seed_fit='local'`` much less so. By default the
  seeding is the local fit with merging (above), which seeds fewer sources
  than MATLAB where MATLAB seeds one source two or three times.
* The per-trial peak fits run in the background; ``--no-trial-peaks``
  leaves ``per_trial_act_im_peaks`` and ``per_trial_num_peaks`` out.
* A trial without any sample at the selected pixels is skipped (MATLAB
  would fail on it).
* The patchwise alignment's patches are k-means clusters drawn with numpy's
  generator, not MATLAB's, so they differ from MATLAB's; given MATLAB's
  patches the fit agrees with MATLAB's to rounding (1e-12 px on 780125).
* Not ported: recordings other
  than SLAP2, the ROI-drawing GUI and the import of post-acquisition
  annotations (an existing ``annotations.h5`` is read).

One run at a glance
-------------------

``giant silo-view [RUN]`` serves a page (http://127.0.0.1:8792 by default)
for looking at one completed run. It needs nothing but the run folder
(``experiment_summary.h5``, directly or in ``source_extraction/``):
``per_trial_summary.h5`` adds each source's SNR per trial and each
trial's images, the plan files (``silo/plan/path<d>.h5``) add the seeds
that were never extracted and the trial-to-trial alignment's numbers, and
the localization files (``silo/localize``) add each trial's images before
that alignment. Nothing is written. Without ``RUN`` the page starts with its **Open
completed SILo run** dialog, which lists the server's folders and marks
the ones that hold a run; the same button switches runs. ``--root`` sets
the folder the dialog starts in; ``--host``, ``--port`` and
``--no-browser`` are as for ``giant view``.

.. code-block:: bash

   giant silo-view runs/net
   giant silo-view --root /data/sessions      # choose on the page

The page shows one imaging path at a time.

**Image.** Layers, each with its own colour scale, opacity and key:

* the base image: the mean image or the F0 image of either channel
  (``visualizations/mean_im``, ``F0_im``);
* the combined activity image the seeds were found in
  (``visualizations/act_im``), in robust SDs above its median (the unit
  of ``peak_th``);
* the footprints of the saved sources (``sources/spatial/profiles``): an
  outline per source, or filled and coloured by source, by the number of
  footprints on a pixel or by weight;
* the seeds, marked by what became of each: a saved source; removed by
  the kinetics test; removed by the evidence test
  (``sources/rejected``, where ``weak`` tells the two apart); never
  extracted (a seed of the plan file whose pixel has neither a saved nor
  a removed source). Each kind can be hidden, and the pointer on a seed
  gives the values the tests judged it by;
* the ROIs (``user_rois/mask``) with their labels.

A click on a seed or a footprint chooses that source (again: the next
footprint on the same pixel); a click inside an ROI chooses the ROI.

**Trials.** A bar under the image puts one trial's own images in place
of the session's (``k`` switches between the two, ``[`` and ``]`` step,
``Space`` flips through the trials, ``j`` goes to the next kind of
image):

* *aligned to the session*: the trial's mean, F0 and activity image in
  the session's frame, as SILo averaged them (``per_trial_mean_im``,
  ``per_trial_F0_im``, ``per_trial_act_im`` of the per-trial summary);
* *as registered*: the mean image of the trial's registered movie, before
  the trial-to-trial alignment (``mean_im`` of the trial's localization
  file), placed where the trial's image starts on the raster. For a trial
  SILo was not given (registration failed) it is registration's own
  ``meanIM``, when the session's ``trial_table.h5`` is in the run folder,
  next to it or one folder above;
* *first half*, *second half*: the mean of each half of the registered
  movie (``half_ims``); a difference between the two is movement that
  registration left within the trial.

The seeds, footprints and ROIs stay in the session's frame, so on the
images before the alignment they are off by the trial's shift. The colour
scale does not change from trial to trial. The bar's strip has one bar
per trial: the correlation of its mean image with the alignment's
template (the dashed line is what an extracted trial exceeds), the size
of its shift, the share of its frames SILo discarded, or the range of
registration's shifts within it. Blue trials were extracted, orange ones
were dropped by the alignment check, red ones were not given to SILo.
Pressing or dragging on the strip chooses a trial; the pointer on a bar
gives the trial's file name and numbers.

**Traces.** Under the image, for the chosen source: ``dF_ls`` and
``dF_denoised`` of either channel, as saved, on top of the source's
baseline (``F0 + dF``) or divided by it (``dF / F0``), with ``F0``,
``F0_core``, the fitted ``events`` and the residual noise (one robust SD
of ``dF_ls - dF_denoised``, also given as a number) as overlays; the
frames SILo discarded are shaded and the trials are marked. The baselines
are drawn on the traces' axis, in the same units (they are not drawn in
``dF / F0``). For an ROI the traces are ``user_rois/F`` and ``Fsvd``. The numbers above the plot are
the source's SNR, kinetic score and number of events, footprint size and
width, and its SNR in each trial (a click on that strip goes to the
trial). Time is recorded time: the trials one after another, without the
gaps between them.

Limits are set by dragging: drag the plot to scroll in time (and
vertically, when the Y limits are not on auto), the wheel zooms in time
at the pointer (Shift: in Y), dragging the Y axis or the time axis
stretches it about the pointer, Shift-drag draws a box whose sides become
the limits, the strip above the plot shows the whole recording with the
window on it, and a double-click goes back to everything. ``?`` on the
page lists the keys.

**Movie.** The page's second mode (``Tab``) shows every imaging path side
by side: the mean or F0 image of either channel, and over it the fitted
activity, played one trial at a time with the paths in step. A frame's
fitted activity is, per pixel, the sum over the saved sources of footprint
weight times ``dF_denoised`` (activity channel), in raw counts: the
product ``giant view`` renders into each trial's own 80 Hz movie, drawn
here on the consensus canvas with the summary's footprints and at SILo's
frame rate, so that it needs no movie and can lie over the static image.
Its colour scale starts as ``giant view``'s (that colour map, square
root, 0 to the 99.9th percentile over the imaged pixels, taken from frames
spread through the first trial shown) and can be changed, as can the base
image's; the base image's low and high are in units of each panel's own
automatic range, so that one setting serves every path. The strip under
the panels is each path's summed fitted activity over the trial (discarded
frames shaded): press or drag in it to go to a time. Space plays (1/20 of
real time to twice it; frames a screen refresh would skip are averaged
in), the arrow keys step frames, ``[`` and ``]`` change the trial.

``giant view`` (next section) compares runs and shows the registered movie
with the fit and what it leaves; ``giant silo-view`` reads a whole run in
a second or two because it reads one source's or one trial's traces at a
time.

Viewing a run
-------------

``giant view RUN [RUN ...]`` serves a page (http://127.0.0.1:8766 by
default) for inspecting SILo runs by eye. A run is a folder with
``experiment_summary.h5`` and ``per_trial_summary.h5`` (directly or in
``source_extraction/``); the page reads only these files, the trial table,
the registered movies and, optionally, the F0 network's baselines, so runs
whose work folder is gone (Code Ocean results) can be viewed too. Two or
more runs of the same session (network against median baseline, new
against old defaults) are compared; ``NAME=FOLDER`` names a run.

.. code-block:: bash

   giant view network=runs/net median=runs/med \
       --table trial_table.h5 --moco-dir motion_correction \
       --baseline-dir baselines

``--table`` defaults to a ``trial_table.h5`` in or above the first run's
folder, ``--moco-dir`` to the table's ``savedr/motion_correction``,
``--data-dir`` (raw ``.dat``/``.meta``, for the lines per cycle) to the
table's ``datadr``; ``--port``, ``--no-browser``, ``--cache-trials``
(trial-paths kept in memory, default 2), ``--kernel`` and ``--blur``
(below).

**Sources view.** Per path, two panels side by side, each showing a run's
combined activity image, one trial's activity image or the mean image
(``visualizations/act_im``, ``per_trial_act_im``, ``mean_im``), with zoom
and pan in step, contrast, and a flicker between the panels (hold, or
alternating). Markers: kept sources at their footprint centroids,
kinetics-rejected sources at their pixels and, when the run kept its plan
files, seeds whose pixel got no source. With two runs, kept sources are
marked by whether the other run has one within 1.5 px (one to one, closest
first). Clicking a source shows its mean footprint, SNR, kinetic score
and footprint width (RMS per axis over the 6 px disk around its pixel),
its traces over all trials at 200 Hz (``dF_ls``, ``dF_denoised``,
``events``, ``F0``) and its largest denoised events, each of which opens
the movie view at the source's position in that trial and frame; the
movie view then steps through the events.

**Movie view.** One trial-path at a time, frame by frame (scroll, play,
average 1-64 frames), all panels in step, with traces of a clicked pixel
or small region below:

* *Aligned movie*: the trial's registered 80 Hz movie
  (``*_REGISTERED_DOWNSAMPLED-80Hz``, activity channel) in the trial's own
  registered frame, not resampled. It is blank at SILo's motion discards
  (``recNegErr``, as the trial loader) and at the frames whose time kernel
  falls mostly on SILo's discarded 200 Hz frames; only the pixels missing
  in less than ``nanThresh`` of the frames, counting the motion discards as
  the trial loader and the exporter do, are shown (held in memory: the
  movie as float32 and the baseline as float16, the activity computed per
  request from sparse footprints).
* *Fitted activity*: every kept source's footprint times its denoised
  trace, rendered in the movie's pixels and frames. Space: each trial's
  footprints (``per_trial_profiles``, on the consensus canvas) are moved
  into the trial's frame through the trial's across-trial map
  (``frame_info/trial_alignment_affine``, or
  ``trial_alignment_displacement`` for patchwise runs): the trial-frame
  footprint at pixel ``q`` is the canvas footprint at the map's inverse of
  ``q``, interpolated bilinearly, the map SILo read the trial's data
  through. Time: each 80 Hz frame averages the 200 Hz traces at SILo's
  frame lines with weights ``exp(-|dline| / dt)`` within ``max(3 dt, P)``
  lines (``P`` lines per cycle from the raw header, else ``3 dt``), leaving
  out SILo's discarded frames. The F0 network's training-data exporter
  (slap2-F0-network ``exportF0TrainingData.m``) uses the movie's own
  ``dt``, ``ceil(mean(diff(DSframes)))`` (``--kernel exporter``; the
  current training targets were made with it). The
  200 Hz frames are themselves averages (``dt200 =
  ceil(mean(diff(lines)))``), so this smooths fast events twice: on
  noiseless injected GFP events it keeps 0.93-0.95 of an event's 80 Hz
  peak. The default, ``--kernel matched``, uses ``sqrt(dt**2 - dt200**2)``
  (123 lines on these rigs) and keeps 0.97-0.99. The page switches between
  the two (Time kernel).
  Kinetics-rejected sources are not rendered (the summaries do not hold
  their traces).
* *Movie - activity*: the residual, what a training target made from the
  run would be; *movie - activity - baseline* with ``--baseline-dir``
  (the network's ``<stem>_BASELINE-80Hz.h5``), and the baseline itself.

Units: raw counts of the registered movie (each pixel's weighted mean of
its raw SLAP2 samples); SILo's traces and F0 are in the same units, and
footprints sum to 1, so a trace is the source's total over its footprint.

Differences from the exporter's rendering: the trial's footprints are
moved through SILo's own across-trial map instead of an offset searched
per trial by correlating movie and activity (an integer offset of the mean
images plus a sub-pixel search), and they are not blurred to match the
movie's shape unless ``--blur SIGMA`` is given (the exporter picks a blur
per trial); and the default time kernel is the matched one, not the
exporter's.

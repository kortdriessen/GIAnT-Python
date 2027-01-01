SILo for SLAP2 raster recordings
================================

``giant silo`` extracts sources from registered SLAP2 multi-ROI (raster)
recordings as GIAnT-MATLAB's ``SILo.m`` (main 5a0673b) does, and writes the
same files: ``source_extraction/experiment_summary.h5``,
``source_extraction/per_trial_summary.h5`` and the trial table's
``source_extraction`` group, in MATLAB's schema (names, sizes as MATLAB's
``h5read`` sees them, classes, ``/row_major = 0``). MATLAB's algorithm is the
default (moving-median localization, the fitted baseline,
``getActImPeaks`` seeding, the kinetics test). With the F0 network's
baselines (``--baseline network``) the plan seeds where the recorded events
exceed their local background instead (below). The alternative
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

The indicator's decay
~~~~~~~~~~~~~~~~~~~~~

``tau_s``, the decay time constant of the activity indicator, sets the
solver's temporal kernel (``ceil(6 tau)`` frames), the localization's
anticausal filter, the ROI traces, the kinetics test, and through the
saved ``params`` the F0 export's activity mask. ``giant silo`` (and every
staged command) takes it from the recording's green-channel indicator,
read from the session's ``acquisition.json`` (searched in ``--moco-dir``,
the trial table's folder, ``--data-dir`` and the table's ``datadr`` with
three folders above them), through the indicator table
:data:`~giant_python.calibration.indicators.INDICATOR_KINETICS`:

=============== ========= ==========================================
indicator       tau       used for
=============== ========= ==========================================
iGluSnFR4f      24 ms     ``tau_s`` (the default, MATLAB's)
iGluSnFR4s      153 ms    ``tau_s``
RCaMP3          150 ms    channel 2 (``tau2_s``, unchanged)
jRGECO1a        150 ms    channel 2 (``tau2_s``, unchanged)
=============== ========= ==========================================

The run prints the indicator and decay it used (stderr) and saves the
decay in ``params`` (``tau_s``) as before. A recording without
``acquisition.json``, or whose green indicator is not in the table, runs at
24 ms with a warning (GFP, which has no events, at 24 ms without one); an
iGluSnFR4f recording runs exactly as before. ``--set tau_s=0.153`` (or
``tau_s`` in a ``--params`` file) always wins over the indicator. ``tau2_s``
(channel 2, 0.15 s) does not follow the indicator. A staged command that
finds no ``acquisition.json`` (``silo-collect`` on a machine without the raw
session) takes the decay that ``giant silo``, ``silo-localize`` or
``silo-prepare`` recorded in the work folder (``indicator_kinetics.json``,
written only for a decay other than 24 ms, and removed by those commands
when they find the default). The indicator table and the baseline-indicator
warning below apply only when the activity is channel 1 (green): with
``--activity-channel 2`` ``tau_s`` stays 0.024 s unless set, as before. ``giant inject`` keeps its own
``--tau-s`` (default 0.024): give 0.153 for iGluSnFR4s events.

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

Seeding from the precision map
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``peak_method='precision_map'``
(:mod:`~giant_python.extraction.raster.precision_map`; ``--set
peak_method=precision_map``) was the network baseline's seeding from
2026-12-11 until 2026-12-24, when the seeding above the local background
(below) replaced it as the default. It seeds where the
recording's localized events pile up rather than at the peaks of the
combined activity image. Its events are the maxima that the shape censor
records and keeps (below; both rules, decided on the recording, with the
elongation test: the network baseline's defaults, which it needs), from the
censor's strength cut on, at their consensus centroids. Each is a Gaussian
whose variance is its localization error, ``0.162**2 + (4.83 / u)**2`` px²
(at least ``0.25**2``), counted only on the pixels its own trial imaged; the
sum over each pixel's imaging time is the map, in events per px² per
minute on a 0.25 px grid. Seeds are the map's maxima whose prominence is at
least 10% of their height and whose height reaches ``seed_threshold`` x
(5 / trials)\ :sup:`0.3` (``--seed-threshold``, default 1.1 events per px²
per minute at five trials: 0.59 at 40), moved three mean-shift steps toward
their events; a seed on a pixel without data or in a soma is dropped, and
so is one within 1.25 px of a higher seed (1.25 px separates sources 1.5 px
apart: on the GFP pairs 15 of 16 such pairs keep both members, 1 of 16 at
1.5 px; wide sources are split somewhat more often). A seed's amplitude in
the plan is the map's height.

A source on the flank of a brighter one often makes no maximum of its own, or
only one that falls short of the prominence rule. A second round
(``seed_second_round_gain``, 50; ``Infinity`` turns it off) therefore looks
at the events rather than the map's maxima:

1. The session's single-source profile is fitted to the median radial
   profile of its isolated bright first-round seeds. Real sources are not
   one Gaussian: their events form a core (SD 0.2-0.4 px on 27 recordings)
   and a halo (1.2-1.75 px) holding 30-80% of them; each event's
   localization variance widens both. Injected sources on GFP recordings are
   far more compact, so the profile is taken from each session's own data.
2. All first-round seeds, each a source of that profile with a free centre
   and event count, are fitted to all events at once (a Poisson-process
   mixture, by EM), with a local background: the events no source takes,
   blurred by 3 px.
3. A score map, the events weighted by one over the fitted intensity at
   them, shows where the events are explained worse than a new source would
   explain them. Its maxima where the map reaches the seed threshold, at
   least 1.25 px from every source, are candidates.
4. A candidate becomes a seed when a source there gains at least
   ``seed_second_round_gain`` in log-likelihood with the fitted sources held
   fixed, takes at least five events, and its own peak rate on the map
   reaches the seed threshold. The new seeds join the fit, which is redone,
   and the search repeats (three rounds at most).

The threshold of 50 was chosen by eye on whole fields of two sessions, as a
conservative one. On 29 ground-truth plans the second round finds as many
injected sources as the shoulder test it replaced (1686 of 2260 against
1687) and adds no false seed on the GFP sets; beside bright sources it finds
more injected dim neighbours (44 of 269 at a gain of 40, against 39). A
second-round seed 1.5 px or less from a first-round one is sometimes one
elongated source cut in two; the spot annotation labels such pairs after the
solve. The shoulder test (``seed_shoulder_gain``) was removed on 2026-12-23:
on event-dense sessions it was most of the plan stage's time.

The threshold falls with the number of trials so that the seeds follow the
evidence: a fixed rate keeps the seed count of short sessions but loses
rare real sources as sessions grow (on 40-trial sessions of 885233 with
injected sources at five event rates, a fixed threshold found none of the
sources with about 0.5 events per trial, the falling one all of them when
isolated and 6 to 7 of 8 when 3-6 px from an active source). The uninjected
copy of the same trials puts 0.2-0.4 seeds per path at the 40 injected
places, and the six GFP sets get 2 false seeds at five trials and 11 at two.
Counting each event only where its trial imaged keeps the rate right at the
edge of the imaged area: pixels imaged by a few trials would otherwise
divide the tails of other trials' events by a small imaging time and seed
there (with it, the seeds grow 1.2-1.5 times from 5 to 40 trials on two
recordings, without it 1.5-2.1 times, mostly at the edge).

The map's settings are refused on the command line where another seeding of
the network baseline would ignore them. Four of the map's constants can be
set for testing how they trade false
and split sources against rare real ones (``--set``, plan stage onward):
``seed_trial_exponent`` (0.3; 0 is a fixed rate), ``seed_second_round_gain``
(50; ``Infinity``: first round only), ``seed_map_merge_px`` (1.25 px, also
the closest a second-round candidate may be to a seed) and
``seed_prominence_share`` (0.1: the drop to the saddle, as a share of its
height, that makes a maximum a first-round seed; larger splits extended
release regions less often). Their defaults are the values described above,
and plans made before they were settings were seeded with them.

A narrow test (``seed_max_narrow_share``, 0.5; 1 turns it off) then judges
each final seed by the recorded maxima within 2 px whose nearest seed it is,
before the solve: a seed is removed when more than half of them were censored
as narrow, sharper and faster-decaying than a point event of the sensor. The
seeds that the kinetics test rejects after the solve sit where most maxima are
narrow, their kept maxima the photon-noise maxima that just passed the rule.
In eight V1 sessions the test removed 926 of the 1079 seeds that the kinetics
test rejected (48 of 2918 kept sources, 1.6%), and none of the 1633 injected
sources' seeds in 19 ground-truth sets (2026-12-20). Besides removing false
sources, it shrinks the solve groups that noise seeds join: on 776266_0109b
the largest groups fell from 83 and 109 sources to 35 and 20, and a trial's
solve from 3598 to 675 CPU seconds. Plans made before the test were seeded
without it, and they are made again.

Seeding above the local background (the network baseline's default)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``peak_method='local_background'``
(:mod:`~giant_python.extraction.raster.background_seeds`), the network
baseline's default since 2026-12-24, seeds from the same events as the
precision map and needs the same
censor, but replaces the map's threshold, its scaling with the trials, the
prominence rule and the second round's gain by one question: are the events
here better explained by a source than by a background that is somewhat denser
here than beside this place?

* The background is local: the events that no source takes, averaged around a
  pixel (3 px) or on the densest of eight lines through it (1.5-3.5 px away on
  both sides), whichever is more. A place on a glowing dendrite is compared
  with the dendrite (after Kort Driessen's own rate, GIAnT-Python#173). It is
  measured again whenever a source is found, so
  bright sources do not hide their neighbours.
* Events count by their strength: those of real sources are stronger than
  those of noise and glow, by nearly the same distributions in every
  recording and for every indicator (the unit of strength is described below).
  The background has its own local rate of strong events.
* A source is kept when its events are 20 times more likely with it than with
  a background that is denser there by up to ``seed_min_rate`` (2) events per
  minute, of the strengths found around it (a log-likelihood of 3). This is a
  test of the excess against the weakest source that counts. A test against no
  excess at all finds any small one significant once the recording is long
  enough, so its seeds become more and weaker with the length: at a
  threshold that leaves as many unconfirmed seeds with half the trials (about
  11 min), it confirms slightly more seeds there than this one (112 against
  108 per path), fewer with 2.3 min (80 against 88), and finds fewer of the
  sources injected in 12-min recordings (68% against 79%; tuning part, seeds
  judged without refits). The scatter of the counts over the trials, in place
  of a Poisson process, does not change this.
* A source of fewer than ``seed_min_rate`` events per minute can still be kept,
  if its events are stronger than those around it.
* Weak sources of their own (Wisconsin fork, 2026-12-31): the search is also
  tested at a second, lower rate, ``seed_weak_rate`` (1). All seeds of
  ``seed_min_rate`` stay, and of what the lower rate finds beyond them a source
  is added only if it stands apart: at least 2.5 px from every seed, and with
  its own spot in the map of the events, which falls to 85% of the source's
  height or less on the way to each seed within 6 px. So weak synapses between
  the others are seeded without splitting strong ones. On three of our
  recordings (six paths, iGluSnFR4f) it adds 68 seeds to 794, where
  ``seed_min_rate=1`` adds 123 net, and 217 of the 246 spine heads drawn on two of them
  have a seed (204 without it, 219 with ``seed_min_rate=1``). On simulated fields without a
  source it adds 8 false seeds per 100 fields that hold 80 px of a strongly
  glowing dendrite and next to none elsewhere. ``--set seed_weak_rate=Infinity``
  turns it off and gives the seeds, and the plan's hash, of Allen's dev.
* Two sources within 2.5 px stay two only if they explain their events better,
  by a log-likelihood of 6, than one source of free shape: large or long
  sources are not cut in two.
* The narrow test (``seed_max_narrow_share``, above) counts the narrow and the
  kept maxima at a seed less what their densities 2.5-5 px around it give
  there, so that a source in noisy tissue is not taken for noise.

The scores below are ``giant_qc.seedbench``'s (all sets, 2026-12-24, without the
weak sources of their own; see CONTRIBUTING.md), per path:

============================================  =============  ================
\                                             precision map  local background
============================================  =============  ================
real recordings, seeds confirmed by the
other half of the trials                      92             88
not confirmed                                 81             23
the same from 2.3 min: confirmed              84             69
not confirmed                                 90             7
seeds within 2.5 px of another                8              7
injected in GFP, found                        84.5%          83.9%
injected in real recordings, 2 min, found     94%            89%
injected in real recordings, 12 min, found    75%            73%
GFP without activity, 20 min: false seeds     0.8            0.5
background of real recordings: false seeds    46             1.1
synthetic glowing dendrites: false seeds      44             0.1
============================================  =============  ================

The number of seeds levels off with the length: 77, 96, 111 and 124 per path
at 2.7, 5.7, 11 and 22 min.

The injected sources that only the precision map finds are at the limit of
what the events can tell (15 events where the background gives 10); it finds
them at the price of the false seeds. A seed's amplitude in the plan is the
map's height.

Two whole sessions were extracted with both (21-24 min, 2026-12-24).
776266_0109b, whose dendrites glow, kept 206 sources instead of 405, and the
kinetics test rejected 14 instead of 75; 794237_0407b kept 350 instead of 368
(there against the precision map with the older shoulder test). Sources that
both kept have the same traces and event sizes (medians within 1%). The
sources left out had 0.5-1.1 events per minute more than their surroundings,
those that both kept 2.4-3.6. Their activity does not move to the sources
that stay, so sums over all sources of a session are smaller (51-95%).

Plans made with the precision map are made again with the new default;
``--set peak_method=precision_map`` keeps them.

The numbers above were measured with strengths in SDs and a cut of 6 (``--set
localization_censor_strength=sd`` gives that seeding), on iGluSnFR4f
recordings.

Strength of an event
~~~~~~~~~~~~~~~~~~~~

The localization filters the Z-scored movie with the sensor's decay and looks
for maxima. A maximum's value in SDs of the filtered movie does not mean the
same everywhere. Photon counts have a heavy upper tail, and a filter averages it
away the more, the more photons it sees: on GFP recordings without events, noise
exceeds 6 SDs 55-190 times per 1000 px and minute through iGluSnFR4f's filter
(24 ms) and 7-10 times through iGluSnFR4s's (153 ms), and through the latter 20
times more often on the brightest quarter of the pixels than on the dimmest. A
cut that suits one indicator is too strict or too loose for another.

The network baseline's seeding therefore uses a calibrated strength
(``localization_censor_strength='calibrated'``,
:mod:`~giant_python.extraction.raster.event_strength`): the value over the SD of
the noise at its pixel, turned into the normal variable of the same tail
probability, with a small correction for how many independent chances per minute
the filter leaves. The noise's SD and skewness follow from the trial itself: its
baseline and gain give each pixel's photon rate, its measured correlation a
photon's response, and the filters are known. Against simulated noise the
calculated SD is within 1% at every pixel, also beside edges of brightness and
holes in the field. Nothing is fitted to an indicator.
A strength of 4, the cut, is passed by noise about equally often whatever the
filter, the brightness or the gain. The correlation of the noise is not what
makes SDs differ: normal noise with the same correlation passes 6 SDs 0.7 and
1.8 times per 1000 px and minute.

A large event of a slow sensor stays above the cut for many frames, and noise on
its flanks makes further maxima there, with scattered positions. A maximum of
which stronger ones around it explain more than half (the shape that an event
leaves in the filtered movie) therefore does not count. Without this rule, 120
iGluSnFR4s sources with large events gave 11 second seeds beside them. The other
maxima keep their full strength, so real events that follow each other closely
are not weakened.

One set of constants serves both indicators:

* *Background:* its strengths are mostly those of real tissue away from its
  sources (780125). Its glow and unresolved activity give more strong events
  than GFP's noise.
* *Sources:* in units of the cut, the strengths of their events and the error of
  their positions are those of the SD unit. They hold for real sources. Injected
  ones are points in still tissue: their positions scatter half as much (0.44-0.61
  against 0.93-0.96 px at the cut), and constants measured on them alone lost 15%
  of the seeds of 780125 that its other trials confirm.

The seeding in SDs (cut 6) and in this unit (cut 4), with the same
``seed_min_rate`` of 2, on GFP recordings of three mice and on recordings of
three iGluSnFR4f mice with injected sources (2026-12-30; found of injected on
both paths, false seeds in brackets):

=============================================  ===============  ===============
\                                              strength in SDs  calibrated
=============================================  ===============  ===============
iGluSnFR4s, small events, 890919 (tuning)      21 of 120 (1)    46 of 120 (1)
iGluSnFR4s, small events, 895958               70 of 120 (0)    89 of 120 (0)
iGluSnFR4s, events of all sizes, two mice      238 of 240 (1)   238 of 240 (1)
iGluSnFR4f in GFP: bright sources (tuning)     120 of 120 (0)   120 of 120 (0)
dim sources (tuning)                           143 of 219 (0)   142 of 219 (0)
pairs 2-5 px apart                             208 of 226 (0)   207 of 226 (0)
co-active pairs, two designs                   446 of 455 (0)   441 of 455 (0)
270 sources of all sizes                       114 of 540 (0)   114 of 540 (0)
iGluSnFR4f in 780125, trials 1-5 (tuning)      61 of 80         60 of 80
iGluSnFR4f in 780125, trials 20-24             70 of 80         70 of 80
iGluSnFR4f in 885233 (tuning)                  29 of 80         33 of 80
iGluSnFR4f in a recording of another rig       58 of 80         58 of 80
no events, iGluSnFR4s's filter, two mice       1                1
no events, iGluSnFR4f's filter, three mice     0                0
=============================================  ===============  ===============

The seeds of 780125 that are not injected are its own sources. Of those from
trials 1-5, trials 20-24 confirm 199 of 227 in SDs and 195 of 233 in this unit;
the other way round it is 205 of 236 and 200 of 233. (Confirmed: the other
trials' events within 1.5 px exceed what the surroundings give by 2 SDs and by 2
per minute.)

In a real iGluSnFR4s mouse (837962, 65 trials, 50 min) the two seedings are
level. Seeded on every other trial and tested on the others with the benchmark's
``confirm``, both halves and paths together, 219 of 265 seeds are confirmed in
SDs and 224 of 272 in this unit. In that recording a strength of 4 is 5.4 SDs,
so the cut loosens less than in GFP, and an event that makes several maxima
counts once, so sources with fewer than 2 events a minute are not seeded.

On long iGluSnFR4f recordings the two are level as well. All recordings of the
benchmark were localized again in this unit (2026-12-30), and both seedings
were scored in full, per path:

============================================  ===============  ===============
\                                             strength in SDs  calibrated
============================================  ===============  ===============
real recordings, seeds confirmed by the
other half of the trials                      88               88
not confirmed                                 23               25
seeds within 2.5 px of another                7.3              9.5
the same from 2.3 min: confirmed              69               68
not confirmed                                 7                8
injected in GFP, found                        83.9%            83.4%
injected in real recordings, 2 min, found     89%              89%
injected in real recordings, 12 min, found    73%              72%
GFP without activity, 20 min: false seeds     0.5              0.6
background of real recordings: false seeds    1.1              0.5
synthetic glowing dendrites: false seeds      0.1              0.0
============================================  ===============  ===============

Single recordings change, because the cut moves with their brightness and noise.
Where a strength of 4 is stricter than 6 SDs (0.7-0.8 times as many events pass:
two sessions of 776270, 885233, 776266_0109b), 5-12% fewer seeds are confirmed;
where it is looser (1.3-1.5 times as many: three sessions of 794237), 4-16% more
are. (Confirmed with the events in SDs. With those of this unit the changes are
-10 to +3% and +6 to +19%.)

The unit applies to the seeding above the local background. The precision map and
the median baseline keep SDs (cuts 6 and 8), and so does a run that sets
``localization_censor_u`` or ``localization_censor_wide_u`` without a unit.

The evidence test (``min_source_event_rate``, below) is off with the
network baseline since 2026-12-11: the seeding tests each source's evidence
itself. ``getactimpeaks``
stays the median baseline's (MATLAB's) seeding, and ``--set
peak_method=getactimpeaks`` gives it with the network baseline.

Seed thresholds for dim sources
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

MATLAB's seed threshold counts in robust SDs of the combined activity
image itself (``peak_th``), so it rises with the number of pixels that
carry real activity. GIAnT-Python#51 added options for the Gaussian seeding
of more of the dim sources; none is MATLAB's. From 2026-11-28 until the
precision map the network baseline seeded at MATLAB's threshold 3 (it was
8) with the evidence test ``min_source_event_rate`` 2 for the sources
seeded below ``peak_th`` + 2 (``evidence_margin``; below). The evidence test
is now off with both baselines, and the other option is off with either
baseline (the null seed thresholds, ``seed_acceptance``, were removed on
2026-12-11):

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
  seeds are kept whatever their evidence. With the local background, the
  precision map or
  ``peak_method='wmf'``, the test judges every source, including on a path
  that used the four-trial fallback. ``min_source_event_rate`` is off
  (0) by default with both baselines (it was 2 with the network baseline's
  Gaussian seeding); ``min_source_snr`` is off with both.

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
Dim sources 2-4 pixels from
a much brighter one mostly have no maximum of their own in the activity
image, and no threshold seeds them.

Shape censor of the localization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When two sources 3 to 4 px apart are active in the same frame, the
localization's filtered movie has one maximum between them, and the
plan can seed a third source there. ``localization_censor`` (``'both'``
decided on the recording with the elongation test by default with the
network baseline, whose seeding uses the events it records; off,
``'none'``, with the moving median) leaves such maxima out of the activity image
instead of splitting them
(:mod:`~giant_python.extraction.raster.censor`). Every maximum of at least
strength ``localization_censor_u`` (4 in the calibrated unit of the network
baseline's seeding, else 6 robust SDs of the trial's filtered movie)
gets shape statistics from the movie minus its baseline (the mean of the
maximum's frame and the next, or in the calibrated unit of as many frames as
the sensor's decay has: 12 for iGluSnFR4s): the second moments along its major and
minor axes about the image's centroid, a sharpness (the centre pixel
minus its 8 neighbours, over the amplitude of a Gaussian of
``sigma_px``) and a decay ratio (frames +3 and +4 over frames 0 and +1; for a
slower sensor as many frames as the image has, half an image after it).
Two rules use them:

* ``'narrow'``: sharper than ``localization_censor_sharp`` (0.8) and
  measured to decay faster than ``localization_censor_decay`` (0.3),
  which point events of the sensor are not (single large photon pulses
  are); an event whose decay ratio is missing (at a trial's end, next to
  frames without data) is not judged fast;
* ``'wide'``: from ``localization_censor_wide_u`` (5.3; 8 SDs), a major-axis moment
  above the threshold of its strength bin that point events exceed with
  probability ``localization_censor_level`` (0.1). By default
  (``localization_censor_calibration='self'``) the thresholds come from
  the trial's own strong maxima that pass the narrow rule (median plus the
  normal quantile times the robust SD), on the premise that most strong
  events are isolated; ``'model'`` simulates a point source in white
  noise, ``'file'`` reads them from ``localization_censor_thresholds``.

With ``localization_censor_elongation`` the wide rule also needs an
elongation (major minus minor moment) above its bin's threshold, so that
round wide events, such as those of a source wider than the PSF, are not
judged wide.

``localization_censor_scope='recording'`` decides on the whole recording
instead of each trial (:mod:`~giant_python.extraction.raster.
censor_recording`): the localization only records the maxima (with their
centroids, major axes and each pixel's weight in the calibrated image), and
the plan stage pools every trial-path's records to calibrate the
thresholds, maps the path's events to its consensus frame and, with
``localization_censor_pattern``, judges each wide candidate by the
recording's other events around it. Two sources active at once leave
point-like events of each source at both ends of the candidate's major
axis, so the candidate is censored; a source as large as the candidate
leaves its other events centred on it, so the candidate is kept; a
candidate whose width implies sources less than 1.2 px apart is kept too
(no seed could lie between them); without such evidence its width
decides. Only the trials the plan combines take part. The censored maxima leave the trials'
activity images before they are combined; the plan keeps the decisions
(``/censor``), and the spot annotation counts them per spot
(``rec_events``, ``rec_wide``, ``rec_joint``, ``rec_two``, ``rec_one``).
In this scope the bootstrap null is not censored.

``'both'`` applies the two, ``'record'`` only records. The bootstrap null's
movies get the trial's rule, scale and thresholds
(``localization_censor_null``). Each localization file then has a record
of its strong maxima beside it (``*_maxima.npz``: frame, position,
strength, statistics, the rule that censored it), the input of a later
clustering of events.

On injected ground truth (GFP 847983 with pairs that share 25-100% of
their events, 780125 and the existing injected sets; local test of
2026-12-05/06), ``'both'`` at the defaults removed 7 of 9 final sources
between the members of 76 pairs 3-4 px apart sharing 25-50% of their
events and found both members in 71 instead of 69 pairs; pairs that share
no events and isolated sources in groups of 12 or more were unchanged
within 2 points of recovery. It lost recovery of small events in the
brightest groups of 2-6 isolated sources (by 0.1-0.3) and gave up 45% of
the strong events of sources wider than the PSF (sigma 2 px), which stayed
seeded. Localization takes about a fifth longer, and while it scores a
trial or one of its null movies it holds one more copy of the Z-scored
movie at the valid pixels (the statistics need it before the filters).

Deciding on the whole recording (``localization_censor_scope='recording'``
with ``localization_censor_elongation`` and the pattern test; full runs on
13 of the injected sets, 2026-12-06) gave the same result on those pairs
(between 9 -> 2, both members 69 -> 71) and censored 2% instead of 45% of
the strong events of the sources wider than the PSF. Of the brightest-group
losses, the one on 780125's own sources was gone; on a 780125 copy one
source and on an 885233 copy two sources were still lost at seeding, with
the activity image at their pixels unchanged and one or two maxima
censored near them. With 25 bright isolated sources on a 780125 copy
neither scope lost recovery. Without elongation and the pattern test the
width alone also censored the events of pairs 2 px apart that are never
active apart (recovery of their small joint events 1.66 -> 0.95).

On the Code Ocean QC datasets (12 sets: GFP copies, copies of 780125,
885233 and an external recording, and a real 780125 recording; s8_ft
baselines; 2026-12-06), the recording scope with elongation and the
pattern test found the same injected sources within 2 per set, with the
events of every size class found within 0.02 of the default (the dim
set's small events 0.02 lower, and 2 of its 72 dim sources beside bright
ones lost). Sources away from injected ones fell on the GFP copies
(28 -> 20 over the seven sets) and changed by -11 to +7 on the copies of
real recordings (their own sources, without truth); the real 780125
recording kept 366 sources against 369. The run took about the same time
(70 min against 68).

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

The denoised and least-squares traces
-------------------------------------

Each source has two traces. ``dF_denoised`` is the solver's model of the
source: its events, which are nonnegative, convolved with the indicator's
decay. ``dF_ls`` is the least-squares fit of all of the subproblem's
footprints to the data minus the baseline, frame by frame, with no model of
the time course and no penalty (weighted with the network baseline,
``ls_mode='wls'``; unweighted, as in MATLAB, with the moving median).

The events come from an activity fit with an L1 (sparsity) penalty, which
keeps an event only where the data's evidence for it exceeds a threshold
(``lam_z`` normal-equivalent SDs above the median of the source's noise
with the network baseline, ``lam`` otherwise; see "A calibrated event
penalty" in :doc:`variance_and_interpolation`). The debias refit removes the
penalty's shrinkage from the events that were kept but does not restore the
events that were dropped. Events that do not rise clearly above the noise
are therefore lost systematically, and ``events`` and ``dF_denoised``
underestimate the activity of a source with many small events. On injected
ground truth from three recordings (the GFP control recording, 885233 and
780125, with ``s7_ft`` or ``s8_ft`` baselines; December 2026), the events
recovered on average 0.67 to 0.82 of the size of injected events of 0.25 to
1 unit sizes, against 0.91 to 1.00 for events of 1.5 unit sizes and more.
The small events that are found are on average too large, because noise
helps them over the threshold (README, "Known limitations and biases").

``dF_ls`` has no threshold: for given footprints, baseline and pixel
weights it is linear in the data, so an event of any size enters it in
proportion to its size. (With ``ls_mode='wls'`` the weights, each pixel's
variance, are estimated from the negative residuals over all of the
subproblem's frames, so a single event hardly changes them.) This holds
relative to the baseline, which both traces share, and activity that the
baseline takes up is missing from both. The baseline step after the first
activity fit fits each pixel's gain (or, with the moving median, its
baseline model) together with the activity found so far, so the events
that fit dropped raise the baseline slightly (the lower F0 at a lower
``lam_z``, below, comes from this), and the network's baseline takes up
part of the activity of sources closer than about 2 px (above, "dF/F and
the footprint's support").
It is noisier than ``dF_denoised``: every frame carries that frame's full
photon noise, which the activity fit pools over the indicator's decay and
sets to zero between events. It is also more susceptible to mixing of
overlapping sources. Where footprints overlap, the least-squares fit tells
the sources apart only by the shapes of their footprints, so their traces'
noise grows and becomes anticorrelated, and fluorescence that the model
does not explain (a source that was not seeded, or an error in a footprint)
enters the traces of the sources whose footprints it reaches. The
nonnegativity, the decay kernel and the penalty of the activity fit keep
part of both out of ``dF_denoised``.

Lowering ``lam_z`` recovers more of the small events, at the cost of more
false events and a lower F0 (the baseline step after the first activity fit
then subtracts more activity). With ``lam_z=1`` on the same three sets, the
events recovered 0.79 to 0.94 of the size of the smallest injected events;
on the GFP control recording, which has no activity of its own, false events
rose from 151 to 409 per source per minute and F0 went from 2.9-3.8% to
6.6-8.2% below the truth, and F0 fell by 5-8% on the other two sets.
``lam_z=1.33`` gave about a third of the change in false events and F0 and
half to two thirds of the gain for the smallest events. The default stays
at 1.5.

The F0 network's baseline
-------------------------

``baseline_source='network'`` (``--baseline network``) localizes and
extracts with the baselines of the F0 network (slap2-F0-network,
``slap2-f0 predict-registered``: one ``<trial>_BASELINE-80Hz.h5`` per
registered trial-path, on its registered 80 Hz frame, in movie counts)
instead of MATLAB's moving median and baseline fit. The current checkpoints,
``iGluSnFR4f_80Hz_v3`` for iGluSnFR4f
(https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v3)
and ``iGluSnFR4s_80Hz_v1`` for iGluSnFR4s
(https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4s_80Hz_v1),
and the earlier ``iGluSnFR4f_80Hz_v2``
(https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v2), ``iGluSnFR4f_80Hz_v1``
(https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/iGluSnFR4f_80Hz_v1), ``s8_ft``
(https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s8_ft), ``s7_ft``
and ``s6_ft``
(https://github.com/AllenNeuralDynamics/slap2-F0-network/releases/tag/s7_ft)
are public; ``slap2-f0 checkpoint iGluSnFR4f_80Hz_v3`` downloads one once,
checks its SHA-256 and prints its path (``iGluSnFR4f_80Hz_v3``, ``iGluSnFR4f_80Hz_v2``,
``iGluSnFR4s_80Hz_v1``, ``iGluSnFR4f_80Hz_v1`` and ``s8_ft`` read each trial's
``<stem>_REGSTATS-80Hz.h5``, written by ``giant register`` or
``giant reg-stats``; ``iGluSnFR4f_80Hz_v3``, ``iGluSnFR4f_80Hz_v2`` and
``iGluSnFR4s_80Hz_v1`` also read those of the other trials of the same epoch and
path, so keep them all beside the registered movies; ``s7_ft`` needs only the movie
and alignment file). ``iGluSnFR4f_80Hz_v3`` keeps activity that many synapses share
(cortical slow waves, strong responses to stimuli) out of F0, where
``iGluSnFR4f_80Hz_v2`` took much of it in. For activity that lasts for seconds it
needs the statistics of at least four other trials of the same epoch and path; with
fewer, part of such activity can be taken for light. It follows changes of depth where the
alignment file holds the reference stack's images (``stackDepth/planes``, saved by
registration with a reference stack). Where nothing is active its F0 is about 1.5%
too low, so do not mix baselines of the two in one analysis.
All are built for SLAP2 multi-ROI recordings at 80 Hz, the iGluSnFR4f ones
with a blind window of 8 frames on each side (``gap`` 8: the baseline at
frame t never sees frames t - 8 to t + 8, 212.5 ms, at the pixel and at
the pixels within 4 rows and columns, ``box_radius`` 4); with a slower
indicator the events outlast the window and leak into the baseline.
``iGluSnFR4s_80Hz_v1`` hides 46 frames on each side (+-575 ms;
slap2-F0-network#32); use it for iGluSnFR4s recordings only. ``giant silo``,
``silo-localize`` and ``silo-prepare`` therefore compare the indicator a baseline was made for with the
recording's green-channel indicator (above) and print a prominent warning
when they differ (the run goes on): slap2-f0 records it in each baseline
file (attributes ``f0_indicator``, ``f0_tau_s``, ``f0_gap``,
``f0_frame_hz``) and in the checkpoint (its ``indicator`` entry, read for
``--f0-ckpt``); a file or checkpoint without it was made by a released
iGluSnFR4f checkpoint, so it is reported only for recordings of another
indicator (not for recordings without metadata, or of GFP). It is the
default when the baselines are given:

.. code-block:: bash

   # baselines made beforehand (e.g. a GPU step of a pipeline)
   giant silo path/to/trial_table.h5 --baseline-dir path/to/baselines
   # or predicted here for the trial-paths without one (needs slap2-f0;
   # passes --sd and --fast automatically)
   giant silo path/to/trial_table.h5 --f0-ckpt "$(slap2-f0 checkpoint iGluSnFR4f_80Hz_v3)"
   # an iGluSnFR4s recording takes its own checkpoint
   giant silo path/to/trial_table.h5 --f0-ckpt "$(slap2-f0 checkpoint iGluSnFR4s_80Hz_v1)"
   # or predicted separately first (e.g. with --prefetch 2), then SILo
   slap2-f0 predict-registered path/to/motion_correction \
       --ckpt iGluSnFR4f_80Hz_v3 --out path/to/baselines --sd --fast --prefetch 2 --channel 1
   giant silo path/to/trial_table.h5 --baseline-dir path/to/baselines

``--f0-ckpt`` runs ``slap2-f0 predict-registered`` (found on the PATH, or
``--f0-command``) once for every trial-path without a baseline file,
with ``--sd``, ``--fast`` and the run's ``activity_channel``,
``nan_thresh``, ``motion_thresh``, ``discard_initial_s`` and motion
discards (``--motion_discards`` with ``focus_loss_thresh`` and
``focus_z_thresh``: slap2-f0 discards the frames SILo discards; with the
focal-shift rule the loss of in-focus structure is first saved beside the
movies, which slap2-f0 then reads), on the GPU
(``--f0-device cpu`` works, many times slower), into ``--baseline-dir`` or
``<work-dir>/baselines``. ``--fast`` streams each trial in bounded chunks
(about three times faster, with the same baselines to float16 rounding);
giving ``--f0-out-frames 512`` instead uses fixed-size tiles (for example
on an 8 GB display GPU when running the tiled engine).
In a two-colour recording that the run unmixes (``unmixing_matrix``, set or
found from the recording's metadata), the network reads the activity channel
without the other channel's bleed-through (``--unmix_alpha``, the matrix's
:math:`M_{01}/M_{11}`; needs a slap2-f0 from December 2026 on). As recorded,
the network takes the bleed-through into F0, and the unmixing then
subtracts it from the events a second time. ``f0_unmix=false`` keeps the
channel as recorded. The baseline files say how they were made (attribute
``unmix_alpha``): files predicted otherwise than the run unmixes are used
with a warning, and one session does not mix the two. A prediction made
separately needs the option too: ``slap2-f0 predict-registered
--unmix_alpha 0.224``.

GIAnT-Python does not import slap2-f0. Beside each file it predicts it
writes a record (``<trial>_BASELINE-80Hz.json``: those settings, the movie,
alignment and baseline files, the checkpoint's SHA-256 at prediction
time); a baseline whose record does not fit the run, or that another
checkpoint (by its SHA-256) made, is refused, and the
summary takes the checkpoint's identity from the record. Files made
elsewhere (without a record) are used as they are, unless slap2-f0
recorded in them another discard rule than the run's (attribute
``motion_discards``; a file that records none, from before December 2026,
discarded by ``recNegErr`` and is used with a warning); slap2-f0 records
the checkpoint's path and step in them as well. The record identifies files by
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
``photon_scale``              25               ``'auto'`` (:math:`g_2`)
``localization_baseline``     ``'median'``     ``'network'``
``localization_surround``     True             False
``localization_null``         ``'none'``       ``'bootstrap'``
``peak_th``                   3                3
``min_source_event_rate``     0                2
``baseline_mode``             ``'fit'`` (R0)   ``'gain'`` (N1)
``lam_z``                     0                1.5
``lam_level``                 ``'measured'``   ``'law'``
``variance_model``            ``'legacy'``     ``'law'``
``lam_per_frame``             False            True
``lam_center``                ``'median'``     ``'quiet'``
``lam_skew``                  ``'empirical'``  ``'campbell'``
``lam_corr_mode``             ``'constant'``   ``'footprint'``
``gain_prior_sd``             0.0              0.25
``skip_activity_floor``       False            True
``consistent_init``           False            True
``ls_mode``                   ``'ols'``        ``'wls'``
``debias_support``            ``'floor'``      ``'positive'``
============================  ===============  ======================

``activity_variance`` follows the resolved ``lam_z``: ``'fixed'`` above 0,
``'model'`` (MATLAB's) otherwise. With the network's baseline, ``photon_scale``
defaults to ``'auto'`` (measuring each trial's single-photon pulse gain
:math:`g_2 = \mathbb{E}[A^2]/\mathbb{E}[A]` from ``*_REGSTATS-80Hz.h5`` or raw
second differences; ``--photon-scale 25`` restores MATLAB's fixed scale), the
held variance denominator follows the trial's affine noise law
:math:`a T_0 + c` (``variance_model='law'``), and the calibrated penalty
evaluates per-frame noise SDs with Campbell skewness and leave-one-out quiet
centering (``lam_per_frame=True``, ``lam_skew='campbell'``,
``lam_center='quiet'``, ``lam_corr_mode='footprint'``), alongside sub-pixel
``G @ hs`` footprint initialization (``consistent_init=True``), regularized
pixel gains (``gain_prior_sd=0.25``), and gap-masked WLS traces
(``ls_mode='wls'``). Trials whose
baseline file has no ``/sd``, or whose alignment file has no ``varFacDS``,
use the SD measured below the median, with a warning. ``--photon-scale 25
--set lam_z=0 --set variance_model=legacy`` restores the fixed
penalty ``lam`` on MATLAB's 25-count scale (for comparisons with
GIAnT-MATLAB). See "A calibrated event penalty" and "Physical
``photon_scale`` and unified noise-law extraction" in
:doc:`variance_and_interpolation`.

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
With the noise law's penalty it also fits the trial's slope of the law and
stores it with the baseline (``noise_slope``), which every subproblem of
the trial gets.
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
  annotations (an existing ``annotations.h5`` is read). Added: without an
  ``annotations.h5``, an ``ANNOTATIONS.mat`` of earlier SILo versions (in
  savedr, the table's folder or datadr) is imported. Its ROIs are in the
  frame of the registration they were drawn on, which may keep a margin
  around the frame; each path's ROIs are placed by matching the mean image
  of that registered movie (``<fn>.tif`` or ``.h5`` beside the file) to
  this registration's ``meanIM`` of the same trial (log-image correlation
  of at least 0.9 over offsets from either frame edge), and saved as
  ``annotations.h5`` (``--legacy-annotations ignore`` skips the file). And a
  run stops if the acquisition's record (``<raw stem>.annotation.json``)
  lists soma planes but the annotations hold no soma ROI
  (``--allow-missing-soma-rois`` runs anyway; a soma ROI on another path
  than the record's only warns, as the record is the operator's entry).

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
  (by the run's rule, as the trial loader) and at the frames whose time kernel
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

File formats
============

This reference describes the outputs of Python BandSILo and raster SILo and
the external
`GIAnT-MATLAB <https://github.com/AllenNeuralDynamics/GIAnT-MATLAB>`_
schemas used to interpret pre-registered inputs. The full external field
reference is retained even where Python does not consume or emit a field.
Schema descriptions do not imply that every reference file round-trips
losslessly through ``ExperimentSummary``.

Python outputs and write behavior
---------------------------------

BandSILo emits ``experiment_summary.h5`` with source ``profiles``, ``coords``,
``dF_ls``, ``dF_denoised``, ``events``, ``F0``, and ``SNR``; visualizations;
column-vector ``Z_depths``; global ``F``; frame bookkeeping and shifts; and
ROI ``labels``, ``mask``, ``Fsvd``, and ``F``. See :doc:`traces` for trace
estimation and interpretation.

Disabled or enabled-but-empty annotations produce correctly shaped zero-ROI
datasets. The ``annotation_enabled`` attribute on each ``Path{n}/user_rois``
group distinguishes these states. ROI ``Fsvd`` is **not calculated by
BandSILo**: the dataset contains NaN unless values are supplied explicitly
through the model. It is never copied from raw ``F``. Older summaries without
the optional temporal datasets remain readable; rewriting missing optional
data emits NaNs, not fabricated fits.

Raster SILo (:doc:`silo`) writes ``experiment_summary.h5`` and
``per_trial_summary.h5`` in GIAnT-MATLAB's schema, column-major
(``row_major`` 0), as MATLAB's ``saveExperimentSummaryH5`` and
``savePerTrialSummaryH5`` do. The trees and field tables below cover both
producers and mark the fields that only one of them writes; the write
behavior described above (zero-ROI datasets, NaN ``Fsvd``,
``annotation_enabled``) is BandSILo's.
Python BandSILo does not emit ``per_trial_summary.h5``. Band registration products and the band
lookup table are **external inputs**, not Python-generated outputs. Python
loads existing trial tables; raster registration rewrites only their
``motion_correction`` group, in MATLAB layout.

.. warning::

   Summary writes replace supplied path groups but retain unrelated path
   groups and existing root parameters and layout flags. This is neither an
   atomic replacement nor a resume mechanism. Prefer a **fresh output
   location** for a new analysis, and do not mix producers in place.

HDF5 layout
-----------

The implemented codecs use `h5py <https://www.h5py.org/>`_. New Python band
summary and annotation files set ``row_major`` to ``1``: the logical
dimensions below then match each dataset's h5py ``shape``. MATLAB files, and
raster SILo's summaries, set
``row_major`` to ``0`` or omit it; their dimension tuples follow MATLAB
``size()``. The shared decoder inspects the flag and reverses multidimensional
axes as needed to recover logical orientation.

.. list-table:: Layout flag and logical dimensions
   :header-rows: 1
   :widths: 18 32 50

   * - ``row_major``
     - Layout
     - Relation to the dimensions listed below
   * - ``1``
     - Row-major (h5py / NumPy C order)
     - h5py ``shape`` matches the listed logical dimensions.
   * - ``0`` or absent
     - Column-major (MATLAB ``size()``)
     - h5py axes are reversed relative to the listed logical dimensions.

**Emitted vector shapes are preserved on disk.** Band summary frame vectors
retain rank two rather than being squeezed to ``(nFrames,)``. Reference-only
vector shapes describe the external schema, not a Python writer guarantee.
Layout conversion requires schema-specific interpretation and does not imply
full interchangeability. Updating an existing summary preserves its layout
flag; use a fresh destination when changing producers.

Indices, coordinates, and motion signs
--------------------------------------

* Line/frame indices (``first_line``, ``last_line``, ``DSframes``, and
  ``frame_line_idxs``) are **1-indexed**, retaining the SLAP2 convention.
* Summary spatial coordinates (``sources/spatial/coords``, ``act_im_peaks``,
  and per-trial coordinate fields) are **0-indexed**
  ``[z_loc, y_loc, x_loc]``, matching image axes ``(fastz, rows, cols)``.
  ``z_loc`` indexes the fast-z axis; it is not a physical depth.
* Annotation ``position`` and ``center`` use **0-indexed**
  ``[y_loc, x_loc]`` when ``coords_zero_indexed=1``. Absent or zero flags
  denote legacy MATLAB ``images.roi`` coordinates: **1-indexed** ``[x, y]``.
* Images use ``rows x cols`` (row = Y, column = X). ``motionDSr`` and
  ``motionR`` are row shifts; ``motionDSc`` and ``motionC`` are column shifts.
* Python source activity extraction always uses **channel zero**, with NaNs
  in other source-activity channels. Channel count comes from acquisition
  metadata, not ``BandSiloParams``. The external MATLAB parameter
  ``params/activityChannel``, when present, is **1-indexed** into
  ``numChannels``; it is not a Python activity-channel selector or a required
  emitted parameter.

.. warning::

   Public ``FrameInfo.offlineXshifts``, ``offlineYshifts``, and
   ``offlineZshifts`` contain alignment displacement with the standard MATLAB
   SILo sign. Private band reference offsets have the opposite sign and are
   converted once by ``assemble_path_summary()``, not by generic IO.
   Establish producer/alignment provenance before interpreting or changing
   shifts from experimental files. Never negate MATLAB-produced or
   already-correct summaries again. Online shifts are unchanged. Matching
   the sign does not make Python's linear/clamped interpolation equivalent
   to MATLAB's PCHIP/extrapolation.

Schema trees
------------

Trees show files, groups (names ending in ``/``), and datasets. Dimensions
are logical dimensions under the layout convention above. ``Path{n}`` means
one group per imaging path in trial-table order, with disk numbering starting
at one; ``PathSummary.path_index`` is zero-based. Typical two-path recordings
use ``Path1`` and ``Path2``.

Trial table: external input
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A trial table summarizes file locations and analysis-trial structure. Python
loads an existing pre-registered table through ``TrialTable`` / ``Slap2Info``;
it does not create/save the model or append reference stage groups.
``slap2_info`` is SLAP2-specific. In the external pipeline,
``motion_correction`` and ``source_extraction`` are populated downstream::

   trial_table.h5
   ├── datadr
   ├── savedr
   ├── filename
   ├── true_trial_ix
   ├── epoch
   ├── row_major
   ├── slap2_info/
   │   ├── ref_stack/
   │   │   └── Path{n}/
   │   │       ├── IM
   │   │       ├── channels
   │   │       ├── Zs
   │   │       └── dmdPixel2SampleTransform
   │   ├── first_line
   │   ├── last_line
   │   ├── trial_start_time_inferred
   │   └── trial_end_time_from_pc
   ├── motion_correction/
   │   ├── fn_reg_ds
   │   ├── fn_adata
   │   ├── fn_raw
   │   ├── registration_failed
   │   ├── first_line_original
   │   └── align_params/
   └── source_extraction/
       ├── analysis_params/
       └── fn_raw

Alignment data: external registration input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Motion correction saves one alignment HDF5 file per trial. Python reads the
band fields through ``giant_python.io.slap2.load_alignment_data_h5``. Python
registration stores ``slap2/varFacDS`` chunked (one frame per chunk) and
deflate-compressed by default (``var_factor_deflate``); readers that use the
HDF5 library, MATLAB's ``h5read`` included, see the same values. Raster
recordings can be registered in Python (``giant_python.registration``,
``giant register``), which writes the MultiRoiRegistration fields below in
MATLAB layout (``row_major = 0``); band registration is external. Python
registration also saves the settings it used as a JSON string attribute
``align_params`` of the root group (the trial table's ``align_params``
fields except ``overwriteExisting``); struct readers ignore it, and
``register_multiroi`` keeps existing outputs only if it matches the
requested settings. Frames without valid samples get NaN ``motionDSr`` and
``motionDSc`` and an all-NaN movie frame (MATLAB gives them an arbitrary
finite motion); ``interp1(..., 'pchip')``, which SILo uses to upsample the
motion, skips NaN samples but needs two finite ones: a trial of several
frames with fewer than two frames with samples is saved with
``registrationFailed`` set, so that SILo skips it. The tree includes fields
not consumed by BandSILo::

   <trial_stem>_ALIGNMENTDATA.h5
   ├── row_major
   ├── numChannels
   ├── frametime
   ├── alignHz
   ├── motionDSc
   ├── motionDSr
   ├── motionDSz             (BandRegistration; MultiRoiRegistration with refStackTemplate)
   ├── meanIM               (StripRegistration and MultiRoiRegistration)
   ├── recNegErr            (StripRegistration and MultiRoiRegistration)
   ├── motionC              (StripRegistration / Bergamo only)
   ├── motionR              (StripRegistration / Bergamo only)
   ├── motionZ              (reserved; not written by current external scripts)
   ├── brightnessDS         (BandRegistration only)
   ├── logLikelihoodDS      (BandRegistration only)
   ├── DSframes             (MultiRoiRegistration and BandRegistration)
   ├── registrationFailed   (MultiRoiRegistration and BandRegistration)
   └── slap2/               (SLAP2 only)
       ├── onlineMotionXshift
       ├── onlineMotionYshift
       ├── onlineMotionZshift
       ├── varFacDS         (MultiRoiRegistration only)
       ├── Z_depths         (MultiRoiRegistration only)
       ├── cropRow          (MultiRoiRegistration only)
       ├── cropCol          (MultiRoiRegistration only)
       ├── viewC            (MultiRoiRegistration only)
       ├── viewR            (MultiRoiRegistration only)
       ├── trimRows         (MultiRoiRegistration only)
       ├── trimCols         (MultiRoiRegistration only)
       └── unlitMasked      (MultiRoiRegistration only)

GIAnT-Python's registration also writes ``<trial_stem>_REGSTATS-80Hz.h5``
next to the movie: per-trial summary statistics (:doc:`reg_stats`), in a
separate file so that readers of the movie and the alignment file are
unaffected.

Manual annotations
~~~~~~~~~~~~~~~~~~

Manual annotations identify pixels to exclude from analysis or soma pixels
whose signals should be extracted. ROI information is saved in
``annotations.h5``. String fields use UTF-16 code units (``uint16``) for
MATLAB/Python compatibility::

   annotations.h5
   ├── row_major
   ├── coords_zero_indexed
   └── Path{n}/
       ├── dr
       ├── fn
       ├── n_rois
       └── roi_###/
           ├── type
           ├── label
           ├── mask
           ├── position        (polygon; nVertices x 2 [y_loc, x_loc] when flagged)
           ├── center          (circle/ellipse; 1 x 2 [y_loc, x_loc] when flagged)
           ├── semi_axes       (ellipse)
           ├── rotation_angle  (ellipse)
           └── radius          (circle)

Experiment summary
~~~~~~~~~~~~~~~~~~

Source extraction (Source Identification by Activity Localization; SILo)
writes ``experiment_summary.h5`` with extracted sources and experiment data.
The ``total frames`` axis stitches trials from that path in time. The models
are ``ExperimentSummary``, ``Source``, ``UserRoi``, and ``Visualizations``.
*band* and *raster* mark what only BandSILo or only raster SILo writes::

   experiment_summary.h5
   ├── row_major                            1 from BandSILo, 0 from raster SILo
   ├── params/
   └── Path{n}/
       ├── Z_depths                         (fastz x 1)
       ├── sources/
       │   ├── temporal/
       │   │   ├── dF_ls                    (sources x channels x total frames)
       │   │   ├── dF_denoised              (sources x channels x total frames)
       │   │   ├── events                   (sources x channels x total frames)
       │   │   ├── F0                       (sources x channels x total frames)
       │   │   ├── SNR                      (sources x 1)
       │   │   ├── kinetic_score            (sources x 1; raster)
       │   │   └── kinetic_n_events         (sources x 1; raster)
       │   ├── spatial/
       │   │   ├── profiles                 (sources x fastz x rows x cols)
       │   │   ├── coords                   (sources x 3 [z_loc, y_loc, x_loc])
       │   │   └── spot_id                  (sources x 1; raster)
       │   ├── spots/                       (raster; one entry per spot) [attributes: labels, settings]
       │   │   ├── label                    (spots x 1)
       │   │   ├── n_sources                (spots x 1)
       │   │   ├── event_corr               (spots x 1)
       │   │   ├── n_events                 (spots x 1)
       │   │   ├── K                        (spots x 1)
       │   │   ├── power                    (spots x 1)
       │   │   ├── bic_gain                 (spots x 1)
       │   │   ├── cloud_major_px           (spots x 1)
       │   │   ├── cloud_minor_px           (spots x 1)
       │   │   ├── center_row               (spots x 1)
       │   │   └── center_col               (spots x 1)
       │   └── rejected/                    (raster; only when sources were removed)
       │       ├── seed_coords              (removed x 3 [z_loc, y_loc, x_loc])
       │       ├── kinetic_score            (removed x 1)
       │       ├── kinetic_n_events         (removed x 1)
       │       ├── weak                     (removed x 1; with the evidence test)
       │       ├── SNR                      (removed x 1; with the evidence test)
       │       └── event_rate               (removed x 1; with the evidence test)
       ├── user_rois/                       [attribute: annotation_enabled (band)]
       │   ├── labels                       (rois x 1)
       │   ├── mask                         (rois x fastz x rows x cols)
       │   ├── Fsvd                         (rois x channels x total frames; NaN from BandSILo unless supplied)
       │   └── F                            (rois x channels x total frames)
       ├── visualizations/
       │   ├── mean_im                      (channels x fastz x rows x cols)
       │   ├── F0_im                        (channels x fastz x rows x cols; raster, F0 images only)
       │   ├── act_im                       (fastz x rows x cols)
       │   └── act_im_peaks                 (peaks x 3 [z_loc, y_loc, x_loc])
       ├── global/
       │   └── F                            (channels x total frames)
       └── frame_info/
           ├── offlineXshifts               (total frames x 1)
           ├── offlineYshifts               (total frames x 1)
           ├── offlineZshifts               (total frames x 1; band, raster only with axial motion)
           ├── onlineXshifts                (total frames x 1)
           ├── onlineYshifts                (total frames x 1)
           ├── onlineZshifts                (total frames x 1)
           ├── trial_num_frames             (trials x 1)
           ├── frame_line_idxs              (total frames x 1)
           ├── discard_frames               (total frames x 1)
           ├── trial_alignment_affine       (trials x 2 x 3; raster)
           └── trial_alignment_displacement (trials x 2 x rows x cols; raster, patchwise alignment)

Raster SILo's root also carries attributes when a run's baseline is not
MATLAB's algorithm throughout: ``baseline_source``, ``baseline_mode`` and
``localization_baseline``. Two further attributes (JSON) are each written
only when their stage used the network's baseline, so either can be absent:
``network_baseline`` when extraction did, ``localization_network_baseline``
when source finding did (see :doc:`silo`).

Per-trial summary (raster SILo)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Raster SILo writes this file; Python BandSILo does not.** It holds the
fields that vary across analysis trials. Its trial axis matches the trial
table (all analysis trials). Two kinds of fields are missing for different
trials:

* The images and peaks (``per_trial_mean_im``, ``per_trial_act_im``,
  ``per_trial_act_im_peaks``) come from source finding and alignment. They
  are NaN for a trial that was not imaged or not aligned.
* The source fields (``per_trial_profiles``, the row and column of
  ``per_trial_coords``, ``per_trial_SNR``) and ``per_trial_F0_im`` come from
  extraction. They are NaN for a trial that was not source-extracted, for
  example one with fewer than ``min_frames`` frames, although such a trial
  can have frames, images and peaks.

Three fields are never NaN: ``z_loc`` of ``per_trial_coords`` is 0 for every
trial and source, and ``per_trial_num_peaks`` and ``per_trial_F0_coverage``
are 0 where there is nothing to count. The padding rows of
``per_trial_act_im_peaks`` are NaN in all three columns. ``frame_info/trial_num_frames`` of the experiment summary
counts the frames loaded for a trial; it does not say whether the trial was
extracted. A trial was extracted when its slice of ``per_trial_profiles`` is
not NaN::

   per_trial_summary.h5
   ├── row_major
   └── Path{n}/
       ├── sources/
       │   ├── temporal/
       │   │   └── per_trial_SNR            (trials x sources)
       │   └── spatial/
       │       ├── per_trial_profiles       (trials x sources x fastz x rows x cols)
       │       └── per_trial_coords         (trials x sources x 3 [z_loc, y_loc, x_loc])
       ├── user_rois/                       (F0 images only)
       │   ├── per_trial_F0                 (rois x channels x trials)
       │   └── per_trial_F0_coverage        (rois x trials)
       └── visualizations/
           ├── per_trial_mean_im            (trials x channels x fastz x rows x cols)
           ├── per_trial_F0_im              (trials x channels x fastz x rows x cols; F0 images only)
           ├── per_trial_act_im             (trials x fastz x rows x cols)
           ├── per_trial_act_im_peaks       (trials x max_peaks x 3 [z_loc, y_loc, x_loc])
           └── per_trial_num_peaks          (trials x 1)

``per_trial_profiles`` is stored deflate-compressed (with the shuffle filter)
in chunks of one image column, as it is written and read; the footprints are
mostly zeros, which would otherwise take trials x sources x pixels x 4 bytes.
Readers that use the HDF5 library, MATLAB's ``h5read`` included, see the same
values.

Band registration lookup table: external input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

External MATLAB ``BandRegistration`` builds
``motion_correction/bandRegLookupTable.h5``. Python consumes this file;
registration and lookup-table generation are not implemented. XY search
limits are shared across paths; superpixel and reference-stack data are
per-path::

   bandRegLookupTable.h5
   ├── xPre
   ├── xPost
   ├── yPre
   ├── yPost
   ├── row_major
   └── Path{n}/
       ├── likelihood_means  (Y x X x Z x C x nSP)
       ├── allSuperPixelIDs  (nSP x 1)
       ├── sparseMaskInds    (N x 2)
       ├── zPre
       ├── zPost
       └── fastZ2RefZ

Field descriptions
------------------

These tables retain the full external reference fields alongside Python
outputs. Band registration outputs are inputs to Python; the per-trial
summary is written by raster SILo only. The layout flag has the same meaning in
each table: ``1`` means the listed dimensions match h5py ``shape``; ``0`` or
absence means MATLAB layout.

Trial table fields
~~~~~~~~~~~~~~~~~~

.. list-table:: ``trial_table.h5`` (external input)
   :header-rows: 1
   :widths: 30 20 12 38

   * - Field
     - Size
     - Data type
     - Description
   * - ``row_major``
     - 1 x 1
     - uint8
     - Layout flag; if absent, assume column-major (``0``).
   * - ``datadr``
     - 1 x 1
     - string
     - Data directory location.
   * - ``savedr``
     - 1 x 1
     - string
     - Results directory location.
   * - ``filename``
     - nPaths x total trials
     - string (ragged)
     - Relative file name from ``datadr``.
   * - ``true_trial_ix``
     - nPaths x total trials
     - integer
     - Trial indices unraveled by epochs.
   * - ``epoch``
     - nPaths x total trials
     - integer
     - Epoch numbers.
   * - ``slap2_info``
     - —
     - group
     - Only saved for SLAP2 experiments.
   * - ``slap2_info/ref_stack/Path{n}/IM``
     - image dims
     - numeric
     - Reference stack image.
   * - ``slap2_info/ref_stack/Path{n}/channels``
     - 1 x nChannels
     - numeric
     - Color channels.
   * - ``slap2_info/ref_stack/Path{n}/Zs``
     - 1 x nZ
     - numeric
     - Z positions.
   * - ``slap2_info/ref_stack/Path{n}/dmdPixel2SampleTransform``
     - 3 x 3
     - numeric
     - Transformation matrix.
   * - ``slap2_info/first_line``
     - nPaths x total trials
     - integer
     - First line of each trial (1-indexed).
   * - ``slap2_info/last_line``
     - nPaths x total trials
     - integer
     - Last line of each trial (1-indexed).
   * - ``slap2_info/trial_start_time_inferred``
     - 1 x total trials
     - integer
     - Inferred trial start times.
   * - ``slap2_info/trial_end_time_from_pc``
     - 1 x total trials
     - integer
     - Trial end times from PC.
   * - ``motion_correction``
     - —
     - group
     - Written by the external motion-correction stage.
   * - ``motion_correction/fn_reg_ds``
     - nPaths x total trials
     - string
     - Registered and downsampled movie filename, ``.tif`` or ``.h5``
       (empty where Python registration raised or the cell has no
       recording).
   * - ``motion_correction/fn_adata``
     - nPaths x total trials
     - string
     - Alignment metadata ``_ALIGNMENTDATA.h5`` filename (empty where
       Python registration raised or the cell has no recording).
   * - ``motion_correction/fn_raw``
     - nPaths x total trials
     - string
     - Registered raw-resolution file (Bergamo only).
   * - ``motion_correction/registration_failed``
     - nPaths x total trials
     - bool
     - Whether registration failed (true for cells of a ragged table
       without a recording, which Python registration skips).
   * - ``motion_correction/first_line_original``
     - nPaths x total trials
     - integer
     - Original ``slap2_info/first_line`` before reVolt adjustment.
   * - ``motion_correction/align_params``
     - —
     - group/struct
     - Alignment parameters used.
   * - ``source_extraction``
     - —
     - group
     - Written by the external source-extraction stage.
   * - ``source_extraction/analysis_params``
     - —
     - group/struct
     - Analysis parameters used.
   * - ``source_extraction/fn_raw``
     - nPaths x total trials
     - string
     - Raw file source extraction reads from per trial.

Alignment data fields
~~~~~~~~~~~~~~~~~~~~~

All three external motion-correction backends write ``numChannels``,
``frametime``, ``alignHz``, ``motionDSc``, and ``motionDSr``.
``meanIM`` and ``recNegErr`` are written by StripRegistration and
MultiRoiRegistration, but not BandRegistration. ``motionC`` and ``motionR``
are StripRegistration/Bergamo-only. Both SLAP2 backends write ``DSframes``
and ``registrationFailed``. ``brightnessDS`` and ``logLikelihoodDS`` are
BandRegistration-only. The ``slap2`` group is populated only for SLAP2.

.. list-table:: ``<trial_stem>_ALIGNMENTDATA.h5`` (external registration input)
   :header-rows: 1
   :widths: 28 22 12 38

   * - Field
     - Size
     - Data type
     - Description
   * - ``row_major``
     - 1 x 1
     - uint8
     - Layout flag.
   * - ``numChannels``
     - 1 x 1
     - integer
     - Number of channels in the recording.
   * - ``meanIM``
     - channels x rows x cols
     - single
     - Per-channel mean of motion-corrected frames; not written by BandRegistration.
   * - ``frametime``
     - 1 x 1
     - numeric
     - Seconds per downsampled frame.
   * - ``alignHz``
     - 1 x 1
     - numeric
     - Frame rate (Hz) at which alignment was performed.
   * - ``motionDSc``
     - 1 x nDSframes
     - numeric
     - Inferred column shift per downsampled frame.
   * - ``motionDSr``
     - 1 x nDSframes
     - numeric
     - Inferred row shift per downsampled frame.
   * - ``motionDSz``
     - 1 x nDSframes
     - numeric
     - Inferred Z shift per downsampled frame. Always written by BandRegistration;
       written by MultiRoiRegistration only with ``refStackTemplate`` enabled;
       never written by StripRegistration.
   * - ``recNegErr``
     - 1 x nDSframes
     - numeric
     - Per-frame reconstruction error; alignment QC metric used for motion
       censoring. Not written by BandRegistration.
   * - ``brightnessDS``
     - nDSframes x channels
     - numeric
     - BandRegistration-only per-channel brightness/scaling factor at the
       selected motion shift.
   * - ``logLikelihoodDS``
     - nDSframes x 1
     - numeric
     - BandRegistration-only peak log-likelihood of the motion match per
       downsampled frame.
   * - ``motionC``
     - 1 x nFrames
     - numeric
     - Column shift upsampled to raw frame rate (Bergamo only).
   * - ``motionR``
     - 1 x nFrames
     - numeric
     - Row shift upsampled to raw frame rate (Bergamo only).
   * - ``motionZ``
     - 1 x nFrames
     - numeric
     - Reserved Z shift upsampled to raw frame rate; not written by any
       current external script.
   * - ``DSframes``
     - 1 x nDSframes
     - integer
     - Line indices of each downsampled frame (1-indexed); SLAP2 only,
       MultiRoiRegistration and BandRegistration.
   * - ``registrationFailed``
     - 1 x 1
     - bool
     - Whether registration failed for this trial; SLAP2 only,
       MultiRoiRegistration and BandRegistration.
   * - ``slap2``
     - —
     - group
     - Only saved for SLAP2 experiments.
   * - ``slap2/varFacDS``
     - rows x cols x nDSframes
     - numeric
     - MultiRoiRegistration-only variance factor; multiply pixel intensity
       by it to obtain a value proportional to its variance.
   * - ``slap2/Z_depths``
     - fastz x 1
     - numeric
     - MultiRoiRegistration-only imaged Z depths from microscope metadata.
   * - ``slap2/cropRow``
     - 1 x 1
     - integer
     - MultiRoiRegistration-only row offset to add to ROIs to index the
       original recording.
   * - ``slap2/cropCol``
     - 1 x 1
     - integer
     - MultiRoiRegistration-only column offset to add to ROIs to index the
       original recording.
   * - ``slap2/viewC``
     - (rows+2·maxshift) x (cols+2·maxshift)
     - numeric
     - MultiRoiRegistration-only column interpolation grid for remapping
       into saved TIFF space.
   * - ``slap2/viewR``
     - (rows+2·maxshift) x (cols+2·maxshift)
     - numeric
     - MultiRoiRegistration-only row interpolation grid for remapping
       into saved TIFF space.
   * - ``slap2/trimRows``
     - 1 x nTrimRows
     - integer
     - MultiRoiRegistration-only row indices used to remap images from
       the datafile into saved TIFF space.
   * - ``slap2/trimCols``
     - 1 x nTrimCols
     - integer
     - MultiRoiRegistration-only column indices used to remap images from
       the datafile into saved TIFF space.
   * - ``slap2/onlineMotionXshift``
     - 1 x nDSframes
     - numeric
     - Online motion-correction X shift from the microscope.
   * - ``slap2/onlineMotionYshift``
     - 1 x nDSframes
     - numeric
     - Online motion-correction Y shift from the microscope.
   * - ``slap2/onlineMotionZshift``
     - 1 x nDSframes
     - numeric
     - Online motion-correction Z shift from the microscope.
   * - ``slap2/unlitMasked``
     - 1 x 1
     - bool
     - MultiRoiRegistration-only: whether the frames left out the samples
       taken behind the DMD curtain (see ``giant_python.io.slap2_raster``).
       Missing in files registered before it was introduced, whose frames
       kept them.

Band registration lookup fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

External ``BandRegistration`` writes the cached lookup table into
``motion_correction/`` on its first run and loads it on later runs. XY search
limits (``xPre``, ``yPre``, etc.) are shared across paths; each ``Path{n}``
holds superpixel and reference-stack data for one DMD in trial-table order.
``Y``, ``X``, and ``Z`` denote row, column, and reference-stack Z dimensions
of the search cube (``yPre + yPost + 1``, etc.).

.. list-table:: ``bandRegLookupTable.h5`` (external registration input)
   :header-rows: 1
   :widths: 28 22 12 38

   * - Field
     - Size
     - Data type
     - Description
   * - ``row_major``
     - 1 x 1
     - uint8
     - Layout flag.
   * - ``xPre``
     - 1 x 1
     - numeric
     - Maximum column shift searched before the reference position (pixels);
       equals ``align_params.maxshiftXY``.
   * - ``xPost``
     - 1 x 1
     - numeric
     - Maximum column shift searched after the reference position (pixels);
       equals ``align_params.maxshiftXY``.
   * - ``yPre``
     - 1 x 1
     - numeric
     - Maximum row shift searched before the reference position (pixels);
       equals ``align_params.maxshiftXY``.
   * - ``yPost``
     - 1 x 1
     - numeric
     - Maximum row shift searched after the reference position (pixels);
       equals ``align_params.maxshiftXY``.
   * - ``Path{n}``
     - —
     - group
     - One group per imaging path (DMD).
   * - ``Path{n}/likelihood_means``
     - Y x X x Z x C x nSP
     - single
     - Precomputed expected superpixel mean intensity in the padded reference
       stack at each search-cube displacement, per channel and superpixel;
       template for Poisson or correlation motion inference.
   * - ``Path{n}/allSuperPixelIDs``
     - nSP x 1
     - numeric
     - Unique keys ``superPixIdx * 100 + zIdx`` for this path; band-scan pixels
       only when ``bandOnly`` is true.
   * - ``Path{n}/sparseMaskInds``
     - N x 2
     - numeric
     - Sparse ROI definition. Column 1: linear DMD pixel index in
       ``rows x cols x numFastZs`` layout. Column 2: superpixel index (1 … nSP).
   * - ``Path{n}/zPre``
     - 1 x 1
     - numeric
     - Maximum reference-stack Z shift searched before the matched plane
       (planes); capped by ``align_params.maxshiftZ`` and available reference
       Z planes.
   * - ``Path{n}/zPost``
     - 1 x 1
     - numeric
     - Maximum reference-stack Z shift searched after the matched plane
       (planes); capped as for ``zPre``.
   * - ``Path{n}/fastZ2RefZ``
     - numFastZs x 1
     - numeric
     - Maps each imaged fast-Z index to its nearest reference-stack Z plane
       index, used when sampling ``likelihood_means``.

Annotation fields
~~~~~~~~~~~~~~~~~

New files set ``coords_zero_indexed=1`` and store ``position`` / ``center``
as **0-indexed** ``[y_loc, x_loc]`` (row, column). Legacy files without the
flag use MATLAB ``images.roi`` convention: **1-indexed** ``[x, y]``
(column, row).

.. list-table:: ``annotations.h5``
   :header-rows: 1
   :widths: 28 22 12 38

   * - Field
     - Size
     - Data type
     - Description
   * - ``row_major``
     - 1 x 1
     - uint8
     - Layout flag.
   * - ``coords_zero_indexed``
     - 1 x 1
     - uint8
     - When ``1``, ``position`` / ``center`` are 0-indexed
       ``[y_loc, x_loc]``; when absent or ``0``, legacy 1-indexed ``[x, y]``.
   * - ``Path{n}``
     - —
     - group
     - One group per imaging path in trial-table order.
   * - ``Path{n}/dr``
     - 1 x nChars
     - uint16
     - Motion-correction directory used while drawing these ROIs.
   * - ``Path{n}/fn``
     - 1 x nChars
     - uint16
     - Trial stem used when displaying the ROI GUI.
   * - ``Path{n}/n_rois``
     - 1 x 1
     - uint32
     - Number of saved ROI entries for this path.
   * - ``Path{n}/roi_###/type``
     - 1 x nChars
     - uint16
     - ROI geometry: ``polygon``, ``circle``, or ``ellipse``.
   * - ``Path{n}/roi_###/label``
     - 1 x nChars
     - uint16
     - User label, for example ``SOMA``.
   * - ``Path{n}/roi_###/mask``
     - rows x cols
     - uint8
     - Binary ROI mask in image coordinates (1 = included pixel).
   * - ``Path{n}/roi_###/position``
     - nVertices x 2
     - double
     - Polygon vertices ``[y_loc, x_loc]`` when ``coords_zero_indexed=1``;
       otherwise legacy ``[x, y]``.
   * - ``Path{n}/roi_###/center``
     - 1 x 2
     - double
     - Circle/ellipse center ``[y_loc, x_loc]`` when
       ``coords_zero_indexed=1``; otherwise legacy ``[x, y]``.
   * - ``Path{n}/roi_###/semi_axes``
     - 1 x 2
     - double
     - Ellipse semi-axis lengths (ellipse only).
   * - ``Path{n}/roi_###/rotation_angle``
     - 1 x 1
     - double
     - Ellipse rotation angle in degrees (ellipse only).
   * - ``Path{n}/roi_###/radius``
     - 1 x 1
     - double
     - Circle radius (circle only).

Experiment summary fields
~~~~~~~~~~~~~~~~~~~~~~~~~

Pixel/plane coordinates are **0-indexed** ``[z_loc, y_loc, x_loc]``;
``frame_line_idxs`` remains **1-indexed**. BandSILo's writer emits every
dataset of the summary tree that is not marked *raster*, including ``SNR``
and ``offlineZshifts``; missing model SNR values are serialized as NaN.
Raster SILo writes the fields not marked *band* and leaves out those that do
not apply to a run, as the descriptions say. External summaries may omit SNR
or Z shifts when unavailable.

.. list-table:: ``experiment_summary.h5``
   :header-rows: 1
   :widths: 30 22 10 38

   * - Field
     - Size
     - Data type
     - Description
   * - ``row_major``
     - 1 x 1
     - uint8
     - Layout flag: 1 from BandSILo, 0 from raster SILo.
   * - ``params``
     - —
     - group/struct
     - Analysis parameters. Raster SILo writes the ``params`` struct that
       GIAnT-MATLAB's SILo saves (``activityChannel`` is 1-indexed into
       ``numChannels``) and adds a setting without a MATLAB name only when it
       departs from MATLAB's algorithm. BandSILo writes its own settings; its
       activity extraction uses channel zero, not ``activityChannel``.
   * - root attributes
     - —
     - strings
     - *Raster, when the baseline is not MATLAB's algorithm throughout.*
       ``baseline_source``, ``baseline_mode`` and ``localization_baseline``
       name the baseline used. ``network_baseline`` (JSON) lists, per trial and
       path, the baseline file and network checkpoint that extraction used, and
       ``localization_network_baseline`` those that localization used. Each of
       the two is written only when its stage used the network's baseline, so
       either can be absent.
   * - ``Path{n}/``
     - —
     - group
     - One group per imaging path.
   * - ``Path{n}/Z_depths``
     - fastz x 1
     - numeric
     - Z depths per imaging plane (SLAP2). Raster SILo writes it only when the
       depth is known.
   * - ``Path{n}/frame_info/offlineXshifts``
     - total frames x 1
     - numeric
     - Offline registration X displacement per frame, using the public
       alignment sign convention above. From raster SILo it includes the
       trial's shift to the common frame.
   * - ``Path{n}/frame_info/offlineYshifts``
     - total frames x 1
     - numeric
     - Offline registration Y displacement per frame.
   * - ``Path{n}/frame_info/offlineZshifts``
     - total frames x 1
     - numeric
     - Offline registration Z displacement per frame. Emitted by Python
       BandSILo; raster SILo writes it only when the registration estimated
       axial motion; optional in the external schema when 3D alignment is
       absent.
   * - ``Path{n}/frame_info/onlineXshifts``
     - total frames x 1
     - numeric
     - SLAP2 online X shift per frame.
   * - ``Path{n}/frame_info/onlineYshifts``
     - total frames x 1
     - numeric
     - SLAP2 online Y shift per frame.
   * - ``Path{n}/frame_info/onlineZshifts``
     - total frames x 1
     - numeric
     - SLAP2 online Z shift per frame.
   * - ``Path{n}/frame_info/trial_num_frames``
     - trials x 1
     - integer
     - Number of frames contributed by each analysis trial. Raster SILo: one
       entry per trial of the trial table, 0 for a trial without data.
       BandSILo: one entry per trial that contributed frames; trials without
       frames are left out, so the entries need not line up with the trial
       table.
   * - ``Path{n}/frame_info/frame_line_idxs``
     - total frames x 1
     - integer
     - Raw line index (SLAP2) or frame index (other microscopes in the external
       schema) for each stitched-series frame; 1-indexed.
   * - ``Path{n}/frame_info/discard_frames``
     - total frames x 1
     - bool or uint8
     - Frame excluded from analysis, for example by motion censoring. Apply
       this flag instead of relying on NaN: raster SILo sets ``dF_ls`` and
       ``dF_denoised`` to NaN at these frames in every channel, ``events`` only
       in the activity channel, and leaves ``F0`` as fitted.
   * - ``Path{n}/frame_info/trial_alignment_affine``
     - trials x 2 x 3
     - numeric
     - *Raster.* Per-trial affine map ``A`` from the common (across-trial
       aligned) frame to that trial's registered image, in 0-indexed pixels:
       ``[row; col]_trial = A(:, 1:2) * [row; col] + A(:, 3)``. A shift for
       rigid alignment; for patchwise alignment only the affine part of the
       map. NaN for trials that were not aligned.
   * - ``Path{n}/frame_info/trial_alignment_displacement``
     - trials x 2 x rows x cols
     - single
     - *Raster, patchwise alignment (the default).* The full map as a
       displacement field: common-frame pixel ``[row; col]`` is read from the
       trial's registered image at ``[row; col] + displacement(trial, :, row,
       col)``. NaN for trials that were not aligned.
   * - ``Path{n}/visualizations/mean_im``
     - channels x fastz x rows x cols
     - numeric
     - Mean registered image per channel / Z slice.
   * - ``Path{n}/visualizations/F0_im``
     - channels x fastz x rows x cols
     - single
     - *Raster.* Mean over trials of ``per_trial_F0_im`` (raster SILo with F0
       images, ``f0_im_trim_s``; GIAnT-MATLAB's spine-size branch). NaN outside
       the selected pixels and for channels not analyzed.
   * - ``Path{n}/visualizations/act_im``
     - fastz x rows x cols
     - numeric
     - Activity / localization summary image.
   * - ``Path{n}/visualizations/act_im_peaks``
     - peaks x 3
     - numeric
     - Activity-image peak locations ``[z_loc, y_loc, x_loc]``, 0-indexed.
       Raster SILo: one row per kept source, in the order of the sources, with
       ``z_loc`` 0. BandSILo: every detected peak, before the fit orders the
       sources and drops weak ones, so the rows do not correspond to the
       sources; ``z_loc`` is the peak's plane.
   * - ``Path{n}/global/F``
     - channels x total frames
     - numeric
     - Whole-field fluorescence traces, one row per channel.
   * - ``Path{n}/user_rois/labels``
     - rois x 1
     - string
     - User-defined ROI labels (UTF-8 strings in Python summary output). Raster
       SILo writes the ``user_rois`` group only when the session has
       annotations.
   * - ``Path{n}/user_rois/mask``
     - rois x fastz x rows x cols
     - uint8 or bool
     - Stacked binary masks for each user ROI.
   * - ``Path{n}/user_rois/Fsvd``
     - rois x channels x total frames
     - numeric
     - ROI SVD / projection signals. From BandSILo emitted as NaN unless
       explicitly supplied through the model; not computed by BandSILo or
       copied from ``F``.
   * - ``Path{n}/user_rois/F``
     - rois x channels x total frames
     - numeric
     - ROI fluorescence (raw or baseline-corrected according to the producer).
   * - ``Path{n}/user_rois`` attribute ``annotation_enabled``
     - scalar attribute
     - bool
     - *Band.* Python annotation policy: distinguishes disabled from
       enabled-but-empty annotations. Both produce zero-ROI ``labels``,
       ``mask``, ``Fsvd``, and ``F`` datasets with the remaining dimensions
       intact.
   * - ``Path{n}/sources/spatial/profiles``
     - sources x fastz x rows x cols
     - numeric
     - Spatial component / pixel weights per source. Raster SILo: the average
       of the footprints fitted in each trial, summing to 1. BandSILo: one
       footprint per source, fitted to all trials together.
   * - ``Path{n}/sources/spatial/coords``
     - sources x 3
     - numeric
     - Source centers, one ``[z_loc, y_loc, x_loc]`` per row, 0-indexed. Raster
       SILo: the footprint-weighted centroid of ``profiles``. BandSILo: the
       centre of the Gaussian fitted to the source.
   * - ``Path{n}/sources/spatial/spot_id``
     - sources x 1
     - integer
     - *Raster.* The spot each kept source belongs to, numbered from 1 (kept
       sources whose centres lie within ``spot_link_px``, single linkage). See
       :doc:`silo`.
   * - ``Path{n}/sources/temporal/dF_ls``
     - sources x channels x total frames
     - numeric
     - Least-squares fluorescence change (absolute or scaled). BandSILo uses
       baseline re-estimation and processes activity channel zero only; raster
       SILo also fills the other channels it analyzed.
   * - ``Path{n}/sources/temporal/dF_denoised``
     - sources x channels x total frames
     - numeric
     - Fitted convolution fluorescence change, saved alongside least squares
       without a second baseline subtraction. BandSILo's trace contains the
       decay of each trial's fitted initial state, which its ``events`` leave
       out. Missing optional model data serialize as NaN.
   * - ``Path{n}/sources/temporal/events``
     - sources x channels x total frames
     - numeric
     - Nonnegative fitted event amplitudes; BandSILo's exclude each trial's
       initial state. Discarded frames are NaN in the activity channel;
       BandSILo's other channels are NaN.
   * - ``Path{n}/sources/temporal/F0``
     - sources x channels x total frames
     - numeric
     - Baseline estimate used for normalization. BandSILo: based on QR, not the
       transient model. Raster SILo: the source's baseline under its footprint,
       not blanked at discarded frames.
   * - ``Path{n}/sources/temporal/SNR``
     - sources x 1
     - numeric
     - Per-source signal-to-noise ratio metric. Python BandSILo emits this
       dataset (NaN for missing model values); raster SILo writes the mean over
       trials; optional in external summaries.
   * - ``Path{n}/sources/temporal/kinetic_score``
     - sources x 1
     - numeric
     - *Raster.* Kinetics test: the average of the source's strongest
       transients one decay time constant (``tau_s``) after their peak,
       relative to the peak and divided by the indicator's exp(-1). About 1 for
       the indicator's kinetics, about 0 for one-frame transients, NaN with
       fewer than 5 transients.
   * - ``Path{n}/sources/temporal/kinetic_n_events``
     - sources x 1
     - integer
     - *Raster.* Number of transients averaged for ``kinetic_score``.
   * - ``Path{n}/sources/spots``
     - —
     - group
     - *Raster.* The spot annotation, one entry per spot: ``label`` (int8,
       zero-based index into the group's ``labels`` attribute), ``n_sources``,
       ``event_corr``, ``n_events``, ``K``, ``power``, ``bic_gain``,
       ``cloud_major_px``, ``cloud_minor_px``, ``center_row``, ``center_col``
       (each spots x 1), with the settings in the attribute ``settings``
       (JSON). Sources and traces are not changed. See :doc:`silo`.
   * - ``Path{n}/sources/rejected``
     - —
     - group
     - *Raster.* Sources fitted and then removed by the kinetics test or the
       evidence test; written only when any were removed. They were fitted
       together with the saved sources, whose traces are those of the joint
       fit.
   * - ``Path{n}/sources/rejected/seed_coords``
     - removed x 3
     - numeric
     - Seed positions ``[z_loc, y_loc, x_loc]``, 0-indexed, as
       ``visualizations/act_im_peaks``.
   * - ``Path{n}/sources/rejected/kinetic_score``
     - removed x 1
     - numeric
     - Their ``kinetic_score``.
   * - ``Path{n}/sources/rejected/kinetic_n_events``
     - removed x 1
     - integer
     - Their ``kinetic_n_events``.
   * - ``Path{n}/sources/rejected/weak``
     - removed x 1
     - int8
     - 1 if the evidence test removed the source (``min_source_snr``,
       ``min_source_event_rate``), 0 if the kinetics test did. Written with
       ``SNR`` and ``event_rate`` when the evidence test is on; not in MATLAB's
       schema.
   * - ``Path{n}/sources/rejected/SNR``
     - removed x 1
     - numeric
     - The removed sources' SNR (with the evidence test).
   * - ``Path{n}/sources/rejected/event_rate``
     - removed x 1
     - numeric
     - The removed sources' events per minute (with the evidence test).

Per-trial summary fields
~~~~~~~~~~~~~~~~~~~~~~~~

**Raster SILo writes this file; Python BandSILo does not.** The trial axis
includes all analysis trials in the trial table. The images and peaks are
NaN for a trial that was not imaged or not aligned; the source fields and
``per_trial_F0_im`` are NaN for a trial that was not source-extracted, which
can still have frames, images and peaks. ``z_loc`` of ``per_trial_coords``
(0), ``per_trial_num_peaks`` (0) and ``per_trial_F0_coverage`` (0) are never
NaN; the padding rows of ``per_trial_act_im_peaks`` are NaN in all three
columns.
Coordinates use **0-indexed** ``[z_loc, y_loc, x_loc]``.

.. list-table:: ``per_trial_summary.h5``
   :header-rows: 1
   :widths: 30 22 10 38

   * - Field
     - Size
     - Data type
     - Description
   * - ``row_major``
     - 1 x 1
     - uint8
     - Layout flag.
   * - ``Path{n}``
     - —
     - group
     - One group per imaging path.
   * - ``Path{n}/visualizations/per_trial_mean_im``
     - trials x channels x fastz x rows x cols
     - numeric
     - Trial-aligned mean registered image per channel / Z slice.
   * - ``Path{n}/visualizations/per_trial_F0_im``
     - trials x channels x fastz x rows x cols
     - single
     - Each selected pixel's final baseline (F0) averaged over the trial's
       kept frames, less ``f0_im_trim_s`` (1 s) at each end; the mean over
       the subproblems that hold the pixel. NaN outside the selected pixels,
       for channels not analyzed and for trials without extraction. Raster
       SILo with F0 images (GIAnT-MATLAB's spine-size branch).
   * - ``Path{n}/user_rois/per_trial_F0``
     - rois x channels x trials
     - double
     - Mean of ``per_trial_F0_im`` over each user ROI's mask (pixels with a
       value).
   * - ``Path{n}/user_rois/per_trial_F0_coverage``
     - rois x trials
     - double
     - Share of each ROI's mask pixels with an F0 value in the activity
       channel.
   * - ``Path{n}/visualizations/per_trial_act_im``
     - trials x fastz x rows x cols
     - numeric
     - Trial-aligned activity / localization summary image.
   * - ``Path{n}/visualizations/per_trial_act_im_peaks``
     - trials x max_peaks x 3
     - numeric
     - Per-trial detected peak locations ``[z_loc, y_loc, x_loc]``, 0-indexed;
       NaN-padded when a trial has fewer than ``max_peaks``.
   * - ``Path{n}/visualizations/per_trial_num_peaks``
     - trials x 1
     - integer
     - Number of valid peaks per trial.
   * - ``Path{n}/sources/spatial/per_trial_profiles``
     - trials x sources x fastz x rows x cols
     - numeric
     - Spatial component / pixel weights per source per trial.
   * - ``Path{n}/sources/spatial/per_trial_coords``
     - trials x sources x 3
     - numeric
     - Source centers per trial, ``[z_loc, y_loc, x_loc]``, 0-indexed.
   * - ``Path{n}/sources/temporal/per_trial_SNR``
     - trials x sources
     - numeric
     - Per-source SNR for each analysis trial.
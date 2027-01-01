Depth in the reference stack
============================

``giant register`` matches frames in the image plane only, against templates
made from the trial's own frames. If the trial table has a reference stack, it
then estimates how deep in that stack each registered frame was imaged, in
micrometers, and saves it as ``stackDepth`` in the alignment file. The
estimate reads the registered movie and changes neither the movie nor the
motion. Nothing else in GIAnT-Python uses it yet. The F0 network reads the
images of the stack that are saved with it (``planes``), which say how each
pixel changes with depth.

.. code-block:: bash

   giant register path/to/trial_table.h5                  # estimates depths too
   giant register path/to/trial_table.h5 --no-stack-depth # does not
   giant stack-depth path/to/trial_table.h5               # for trials registered earlier

``giant stack-depth`` estimates the depths of movies registered earlier,
GIAnT-Python's and GIAnT-MATLAB's, without registering them again, and writes
them next to each movie (``<stem>_STACKDEPTH-80Hz.h5``, with the same
``stackDepth`` struct). ``giant register`` does this for trials whose outputs
it keeps. A sidecar is ignored once the trial is registered again, its movie
is rewritten, or (where the reader names the stack) the table's stack changes.
Options: ``--moco`` (another motion-correction folder), ``--max-workers``,
``--overwrite``. The command exits with status 1 if a trial-path failed or
none was registered.

Method
------

The depth is the sum of two parts:

* **Slow part.** The mean image of each chunk of at most 10 s (the chunks of
  ``recNegErr``) is correlated with every plane of the stack, and a parabola
  through the best plane and its neighbors gives the chunk's depth.
* **Fast part.** Each frame's depth relative to its chunk. A frame at depth
  *z* is modelled as ``g * T * S(z) / S(z_chunk)``, where *T* is the chunk's
  mean image, *S* the stack at the frames' pixels and *g* the frame's gain.
  Depths within 4 µm of the chunk's are tried in steps of 0.25 µm, and the
  weighted squared error decides.

The stack thus only says how the image changes with depth, and the trial's own
frames what the image looks like. Labeling, bleaching or tissue that changed
since the stack was recorded is in *T*, so it does not read as a change of
depth between frames, while slow drift stays on the stack's own axis, which is
common to all trials of the session.

Before that, the trial's mean image is placed in the stack: all planes and all
lateral offsets within 40 pixels of the position given by the alignment's crop
are searched, and the best is refined to a fraction of a pixel together with
the depth. Pixels are weighted by ``1 / (T + 0.5)``, as photon counts, and
each channel by its own noise. A movie channel is compared with the stack's
channel of the same number; channels that the stack lacks, or that are dark or
flat, are not used. The stack needs at least 5 evenly spaced planes that span
at least 2 µm.

Fields
------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Field
     - Size
     - Meaning
   * - ``z``
     - nDSframes
     - Depth of each frame (µm) on the axis of the stack's ``Zs``. NaN for
       frames without data and frames farther than 4 µm from their chunk.
   * - ``zFast``
     - nDSframes
     - Its part relative to the frame's chunk.
   * - ``zSD``
     - nDSframes
     - Standard error of ``zFast`` from the frame's noise (µm), for
       independent pixels. A lower bound (see below), useful to compare
       frames.
   * - ``chunkStart``, ``chunkZ``, ``chunkCorr``
     - chunks
     - First frame (one-based), depth, and correlation with the stack there.
   * - ``trialZ``, ``placement``, ``placementCorr``
     - 1, 2, 1
     - Depth of the trial's mean image, the DMD row and column of the frames'
       first pixel in the stack (one-based, fractional), and the correlation
       there. Below 0.5 registration logs a warning.
   * - ``planes``, ``planeStep``
     - 3 x channels x rows x columns, 1
     - The stack at the frames' pixels, smoothed: 1 µm (``planeStep``) below
       ``trialZ`` (smaller z), at it, and 1 µm above; NaN outside the stack.
       Missing if the trial lies within 1 µm of an end of the stack, and in
       estimates from before January 2027: ``giant stack-depth`` adds a
       sidecar that has them.
   * - ``channels``, ``stackZs``, ``stackDigest``, ``version``
     -
     - Channels used, the planes' depths, the SHA-256 of the stack, and the
       version of the definition.

From Python:

.. code-block:: python

   from giant_python.registration.depth import read_depth

   depth = read_depth("path/to/motion_correction", "E1T1DMD1")  # None if not saved
   depth.z          # per frame, um
   depth.placement  # row, col, corr, z
   depth.planes     # (3, channels, rows, cols) or None

What the depths mean
--------------------

They say where in the tissue a frame was imaged, after any online motion
correction. They are not the focus offsets that the microscope applied.

Accuracy (30 December 2026, two-channel recording 885233 unless noted):

* **Scale.** Single raw volumes of the reference stack, used as frames at
  known depths, read 1.00 to 1.06 µm per µm within 3 µm of the template's
  depth, on both imaging paths, with the online and with a rebuilt reference
  stack. (The rebuilt stack is an average over volumes that include the ones
  tested, 1 in 45 each.) From 4 µm on, the depth is underestimated or NaN.
* **Shifts.** Shifts simulated in registered frames by the stack's change with
  depth were measured at 2.7 to 3.2 µm for 3 µm, 1.4 to 2.3 µm for 2 µm, and
  0.5 to 1.1 µm for 1 µm (means of 40 frames, two trials on each of two paths;
  simulated and measured with the same or with different stacks). A ramp of
  1.5 µm over a trial was measured with a slope of 0.8 to 1.3.
* **Noise.** 0.02 to 0.06 µm per frame at 80 Hz in 885233, 847983 and 780125
  (from the differences between neighboring frames, so real fast motion is
  included). ``zSD`` was 0.3 to 0.7 of that, 0.5 in the median trial-path:
  neighboring pixels of a registered frame share samples, which it does not
  take into account. On simulated frames with independent pixels it agrees
  with the scatter.
* **Brightness, matching errors and activity.** Frames dimmed or brightened by
  20% read 0.00 to 0.01 µm from their depth, frames shifted by 1 pixel in the
  image plane up to 0.1 µm (means of 40 frames). Injected synaptic events
  (847983, 780125) moved the trial's depth by at most 0.013 µm and single
  frames by 0.002 to 0.016 µm (SD).

Registration takes about 2 s longer per trial-path with a stack of 21 planes
(1,406 frames of 734 x 312 pixels, two channels) and about 7 s with one of 160
planes (1,482 frames of 548 x 496 pixels), because the estimate shares the
reading of the movie with ``focusLoss``. A sidecar reads the movie twice: 9 s
for the first of these trial-paths alone, 20 to 40 s each with six running at
once, and up to several minutes on a computer busy with other work. ``giant
register`` runs ``--max-workers`` of them at once for the trials it keeps, the
first time it runs with this version.

The absolute depth of a trial depends on how well the stack matches the trial,
so ``chunkCorr`` and ``placementCorr`` are worth checking where trials are
compared; the correlations were 0.89 to 0.99 in the recordings above.

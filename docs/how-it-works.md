# gridlock internals

Notes on how gridlock tracks a hand-moved stage over a counting chamber, how it
turns clicks into densities, and how accurate it is. Module names refer to
files in `gridlock/`.

## Problem

A hand count on a counting chamber means scanning dozens of squares through a
camera or eyepiece while keeping track of which square is in view, which
squares are finished, and which cells were already counted in the previous
view. On a Fuchs-Rosenthal chamber the view at 10x spans two to three of its
256 identical 250 um squares, leading to lost places and double counts once the
stage moves. Random sampling of squares or fields, which the counting
statistics assume, is rarely done by hand for the same reason.

## Existing tools

Motorized stages know their position but cost more than most teaching and field
labs can spend on a scope. Freehand mosaicking tools (OpenFlexure's stitching,
Tessera Live, RT-4M and similar) build a picture of the slide from a hand-moved
stage, although as far as I can tell they estimate motion from image content
alone and drift over a large uniform area. A counting chamber is the worst case
for them, since every square looks the same. I could not find a tool that
reports the position on the chamber live and ties the counts to it.

## Ruled grid as position reference

The chamber carries its own reference: lines at an exact, known pitch. A frame
that shows a ruled line gives the position modulo one pitch along that axis
with no drift. Frame-to-frame motion from phase correlation gives the whole
number of squares moved, and drifts like any dead reckoning. gridlock combines
both, taking the whole squares from motion and the position inside the square
from the lines. The motion error never builds up as long as a line is seen
before it reaches half a pitch, which at 10x means one line every few seconds
of scanning.

All positions are in lattice coordinates, rotated by the measured angle `a` of
the ruling relative to the camera:

```text
u = cos(a) * x - sin(a) * y
v = sin(a) * x + cos(a) * y
```

where `x`, `y` are pixels from the frame centre. A ruled line sits at every
multiple of the pitch in `u` and in `v`.

## Line energy profiles

`grid.Projector` projects a frame onto both lattice axes by averaging every
pixel into a 1 px bin along `u` and `v`, using a precomputed index and
`np.bincount`, which takes about 3 ms for both axes of a 640x512 frame. A ruled
line that spans the frame becomes one sharp spike in its profile, while
organisms and noise average out. Bins in the rotated corners hold only a few
pixels and are masked out.

`grid.line_energy` turns a profile into line energy: a high pass with a 5 px
Gaussian (wider than a line, narrower than a square), squared and lightly
smoothed. Squaring makes it polarity blind, as ruled lines image dark, bright,
or as a bright core with dark shoulders depending on focus. The high pass is a
normalised blur so that the masked edges do not bias the baseline.

Each axis is projected separately for the two halves of the frame. A ruled line
crosses the whole frame and shows in both halves at the same place, while an
elongated organism or a diatom chain usually does not.

## Angle + pitch calibration

`grid.estimate_angle` searches for the angle that makes the projections
sharpest, coarse to fine: 1.5 degree steps over 90 degrees on a quarter size
frame, then 0.2 and 0.02 degree steps on a half size frame, then 0.01 degree on
the full frame. The search takes about 0.2 s, and the window runs it on a
worker thread so that the live view keeps updating. The angle is only known
modulo 90 degrees, as the ruling is square.

`grid.estimate_pitch` scans a periodogram of the line energy on both axes (|DFT
coefficient| over total energy at 800 candidate pitches), then climbs to 2x and
3x the best pitch while the multiple still explains the lines about as well,
since a lattice also scores at half and a third of its pitch. The periodogram
always returns something, so two more checks decide whether a pitch is real:

- every line slot the pitch predicts inside the frame must hold line energy, as
  half the real pitch fits two lines just as well and only shows as an empty
  slot halfway between them,
- at least two separate lines on one axis must sit on the lattice, and a least
  squares fit of `position = phase + k * pitch` over every matched line gives
  the final pitch.

The fit is much tighter than the periodogram when only two or three lines are
in view. Lines are taken as energy weighted centres of clusters, as the triple
lines between large Fuchs-Rosenthal squares are one line at this scale, and a
line cut off by the frame edge is left out since its centre is pulled inwards.
That single edge line was enough to put the pitch 2% off on one test crop.
`grid.calibrate` takes the median over a few frames. The scale then comes from
the chamber itself (`um_per_px = pitch_um / pitch_px`), without a stage
micrometer. On the two real captures in `tests/data` the pitch is 236.8 and
236.3 px at 640 px wide, about 1.06 um/px, and every crop of them either finds
the same pitch within 0.5% or none.

## Line phase

Once the pitch is known, `grid.line_phase` measures where the lines sit in the
current frame from the phase of the DFT coefficient of the line energy at the
pitch frequency. It counts as a fix only when:

- the coefficient magnitude is at least 0.45 of the total energy,
- the strongest line energy is at least 12x the median of the profile, and
- both halves of the frame agree on the phase within 0.06 pitch.

These keep a single organism, a bubble edge or a blurred frame from moving the
position.

## Dead reckoning

`track.Tracker` estimates motion by phase correlation between consecutive
frames at half resolution (320x256), after a high pass that removes vignetting
and uneven light. The peak is searched in a window around the previous
velocity, with a radius of 0.45 pitch, then refined to subpixel with a parabola
on each axis. A peak below 0.05 is not trusted, and three in a row mark the
position as lost.

Dust on the sensor and marks on the camera optics stay still while the slide
moves, and pull the correlation towards zero motion. The tracker keeps a slow
exponential average of the high-passed frame, updated only while the stage is
moving, and subtracts it before correlating. Only what rides with the camera
survives that average. On the simulator with 25 dust specks, motion-only drift
stays within 1.3x of a clean run.

## Grid lock

After each motion update, `track.Tracker._snap` measures the line phase on both
axes and moves the position onto the nearest value the lines allow:

```text
correction = wrap(-phase - u, pitch)
```

Corrections larger than 0.3 pitch are flagged as conflicts and ignored, as they
mean the motion estimate or the line fix is wrong. A new tracker starts at an
arbitrary position, so the first line on each axis is taken whatever correction
it asks for.

## Relocalization

While tracking in focus, the tracker keeps keyframes at 128x96 in float16, one
per half frame of travel, in an LRU of up to 1500 (about 36 MB). When lost,
each new sharp frame is correlated against the 24 nearest keyframes within a
reach that grows with the time spent lost. A match needs a peak of at least
0.12, and is refused when a different place matches nearly as well (within 80%
of the best peak), as the ruling repeats every square.

## Focus gating

Focus is the variance of the Laplacian over the variance of the high-passed
frame, relative to the sharpest recent frame. Only frames with good motion
update that reference, so that a burst of garbage frames (a bumped cable, a
hand over the light) cannot raise it. Coverage on the map and new keyframes
only count frames at 50% focus or better, as an out of focus view is not a view
that was counted.

## Square labels + anchoring

The tracker knows the position inside a square exactly but not which square it
started on. `position.Position` adds a whole-square offset that the user sets
once by typing the label of the square under the cross (`C12` is row C, column
12). The arrow keys move that offset by one square when the readout and the
view disagree. In the simulator the true start is known and the anchor is set
automatically.

## Counting rules

A click becomes a mark at its chamber position in um. A mark of the same kind
within 6 um of an existing one is refused, which catches the same cell clicked
again from a later view. Right click removes the nearest mark within 15 um.

A mark belongs to the square its point falls in, except that a cell touching
the top or left line of a square counts for that square and one touching the
bottom or right line counts for the next, the usual hemocytometer rule. This is
a 2 um shift of the boundary (`touch_um`) before the floor. Fields use the same
rule on the field frame. Only squares marked done (or finished fields) count
towards the density, meaning a partly scanned square never enters the result.

## Densities + exact intervals

The density is the total count over the total volume of the finished squares or
fields (a Fuchs-Rosenthal square holds 0.0125 uL). The interval is the exact
Garwood interval for a Poisson mean:

```text
lower = chi2.ppf(alpha / 2, 2n) / 2
upper = chi2.ppf(1 - alpha / 2, 2n + 2) / 2
```

solved in `stats.py` through the regularized incomplete gamma function and a
bisection, with no SciPy dependency. The test table matches SciPy to 1e-3.

The Poisson interval assumes a well mixed sample. `stats.dispersion` runs the
index of dispersion test on the per square counts (variance over mean, against
chi-square with n - 1 degrees of freedom). A small p value means the organisms
are clumped (a badly mixed chamber, or colonies counted as single cells),
meaning the Poisson interval is too narrow. The report and the window flag it.

## Sampling plans

`coverage.random_squares` draws distinct squares and `coverage.random_fields`
draws non-overlapping field centres, uniform over the ruled area with the whole
field inside it. Both come from a printed seed so that a plan can be repeated
or audited. The window shows the next target and directions in squares or um,
and turns the cross green once the view is on it.

## Simulator

`sim.Slide` renders a chamber view at any position with an exact answer. The
ruling is drawn from a lookup table of a bright core with dark shoulders, with
triple lines every 4 squares on a Fuchs-Rosenthal. Organisms and debris come
from a spatial hash of 100 um buckets seeded by position, giving the same
organisms in every view of the same spot. Vignetting, sensor noise, defocus,
motion blur along the stage velocity and sensor dust are optional. A 640x512
frame takes about 19 ms.

`sim.sweep` generates a hand-driven path: an Ornstein-Uhlenbeck velocity for
smooth but uneven knob turns, pauses of 1 to 3 s, and occasional fast slews at
6x the normal speed.

## Accuracy

`gridlock bench` and `docs/figures.py` run the tracker over 3000 simulated
frames (200 s at 15 fps) and compare against the true path:

| Run | Median | 95th percentile | Max | Wrong square |
|---|---|---|---|---|
| Fuchs-Rosenthal, 1.05 um/px, grid lock | 1.1 um | 3.0 um | 77 um | 0% |
| Fuchs-Rosenthal, 1.05 um/px, motion only | 319 um | 610 um | 637 um | 70% |
| Sedgewick-Rafter, 2.6 um/px, grid lock | 3.3 um | 7.8 um | 177 um | 0.1% |

Motion alone picks up most of its error in the slews, where motion blur and
large steps break the correlation. With the lock the error stays at a few um.
The largest error was one frame of a slew at about 1.2 mm/s, 77 um off before
the next line fix corrected it. The view was then lost for 29 frames (2 s)
until a keyframe matched.

On a real capture, a 400x320 window panned over a Fuchs-Rosenthal image with
known offsets is tracked to a median of 0.4 px (about 0.4 um). That pan has no
motion blur or noise beyond the capture's own. It shows that the lines and
debris of a real chamber are enough to lock on, not the accuracy of a live run.

## Performance + memory

Tracking a 640x512 frame takes about 6.3 ms on an M2 Max MacBook Pro: 3 ms for
the two projections, about 1 ms for the phase correlation and the rest for
focus and keyframes. Drawing the window takes about 5 ms more. Camera frames
larger than 640 px wide are downscaled for analysis, and captures save the full
frame.

OpenCV's Cocoa window autoreleases objects that are only freed when an
Objective-C autorelease pool drains, leading to steady memory growth in a
Python loop. `app.run` pushes and pops a pool every frame, the same fix as in
DinoCam. A 5 minute run of the live window on the simulator stayed between 250
and 270 MB. A 40,000 frame run of the same frame and drawing code without the
window (44 min of 15 fps video, a mark every 25 frames) rose from 225 MB to 295
MB over the first 15 minutes as the keyframe LRU and the simulator's bucket
cache filled, then stayed flat and ended at 244 MB. Both caches are capped.

## Limitations

- Only chambers ruled as one uniform lattice. The improved Neubauer mixes
  square sizes and is not supported.
- Square labels follow the camera orientation, and the angle is only known
  modulo 90 degrees. A camera mounted at 90 degrees rotates the labels.
- Fast slews (above about 1 mm/s at 10x) can lose the position for a couple of
  seconds until a known view comes back into focus.
- Calibration needs two ruled lines on one axis in view. At high magnification
  on a Sedgewick-Rafter (1 mm squares) a zoomed out view is needed first.
- The touching-line rule works on click positions, meaning a cell straddling a
  line counts by where you click it. Clicking the cell's centre gives the usual
  rule.

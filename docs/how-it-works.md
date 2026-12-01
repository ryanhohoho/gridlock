# gridlock internals

These notes cover how gridlock tracks a hand-moved stage over a counting
chamber, how it turns clicks into densities, and how accurate it is. Module
names refer to files in `gridlock/`.

## Problem

A hand count on a counting chamber means scanning dozens of squares while
keeping track of which square is in view, which squares are finished, and which
cells were already counted in the previous view. On a Fuchs-Rosenthal chamber
at 10x, the view only shows two to three of the 256 identical 250 um squares.
If the user loses track of the current square, they can skip a square or count
one twice, which changes the area the density is calculated from. Cells near
the edge of the view are also easy to count again after moving the stage, as
they appear in both views. Additionally, picking squares or fields at random by
hand is difficult, even though the counting statistics assume it.

## Existing tools

Motorized stages solve this by reporting their own position, however, they cost
more than most teaching and field labs can spend on a microscope. For manual
stages, freehand mosaicking tools (OpenFlexure's stitching, Tessera Live, RT-4M
and similar) stitch the views into one picture of the slide. As far as I can
tell, they estimate the motion from the picture alone and drift over a large
uniform area. This does not work well on a counting chamber since every square
looks the same. I could not find any tool that tracks the position on the
chamber live and records the counts by square.

## Ruled grid as position reference

I used the chamber's ruled lines as the position reference, since they are
spaced at an exact known pitch and cross at 90 degrees. When a ruled line is in
view, its place in the frame gives the position modulo one pitch along that
axis with no drift. However, the lines cannot tell which square is in view, as
every square looks the same. For the whole squares, gridlock measures the
motion between frames with phase correlation and adds it up, which drifts like
any dead reckoning. On every frame with a clear line, the line position then
corrects the position inside the square. This resets the motion error, as long
as it stays under half a pitch between corrections. At 10x there are always at
least two lines in view, so the position is only at risk when a fast move blurs
the lines.

All positions are in lattice coordinates, rotated by the measured angle `a` of
the ruling relative to the camera:

```text
u = cos(a) * x - sin(a) * y
v = sin(a) * x + cos(a) * y
```

where `x`, `y` are pixels from the frame centre. A ruled line sits at every
multiple of the pitch in `u` and in `v`.

## Line energy profiles

`grid.Projector` averages each frame along both lattice axes into 1 px bins in
`u` and `v`, using a precomputed index and `np.bincount`. Both axes of a
640x512 frame take about 3 ms. Since a ruled line crosses the whole frame, it
shows up as one sharp spike in its profile. Organisms and noise mostly average
out as they only cover part of each row. Bins in the rotated corners hold only
a few pixels, so I mask them out.

`grid.line_energy` turns a profile into line energy by subtracting a 5 px
Gaussian blur (wider than a line, narrower than a square), squaring the result
and smoothing it lightly. Depending on focus, a ruled line can look dark,
bright, or bright with dark edges. Squaring gives a peak in all three cases.
The blur is normalised to keep the masked edges from biasing the baseline.

Each axis is projected separately for the two halves of the frame. A ruled line
crosses the whole frame and shows in both halves at the same place. An
elongated organism or a diatom chain usually only shows in one.

## Angle + pitch calibration

`grid.estimate_angle` looks for the angle that makes the projections sharpest.
The search goes from 1.5 degree steps over 90 degrees on a quarter-size frame,
to 0.2 and 0.02 degree steps on a half-size frame, then 0.01 degree steps on
the full frame. It takes about 0.2 s, and the window runs it on a separate
thread to keep the live view updating. Since the ruling is square, the angle is
only known modulo 90 degrees.

`grid.estimate_pitch` scans a periodogram of the line energy on both axes (|DFT
coefficient| over total energy at 800 candidate pitches). Since a lattice also
scores at half and a third of its pitch, gridlock tries 2x and 3x the best
pitch and keeps the largest multiple that still explains the lines about as
well. The periodogram always returns a peak, so two more checks decide whether
the pitch is real:

- every line slot the pitch predicts inside the frame must hold line energy.
  With two or three lines in view, half the real pitch fits the lines just as
  well and only differs by predicting an empty slot halfway between them,
- at least two separate lines on one axis must sit on the lattice. A least
  squares fit of `position = phase + k * pitch` over every matched line gives
  the final pitch.

The fit is much tighter than the periodogram when only two or three lines are
in view. I take each line as the energy-weighted centre of a cluster, as the
triple lines between large Fuchs-Rosenthal squares merge into one line at this
scale. Lines cut off by the frame edge are left out, since their centres are
pulled inwards. A single edge line put the pitch 2% off on one test crop before
I added this. `grid.calibrate` takes the median over a few frames.

Since the chamber's pitch is known, the scale comes from the chamber itself
(`um_per_px = pitch_um / pitch_px`) without a stage micrometer. On the two real
captures in `tests/data`, the pitch is 236.8 and 236.3 px at 640 px wide (about
1.06 um/px). On every crop of them, the calibration either found the same pitch
within 0.5% or found no pitch.

## Line phase

Once the pitch is known, `grid.line_phase` finds where the lines sit in the
current frame from the phase of the line energy's DFT coefficient at the pitch
frequency. The result only counts as a fix when:

- the coefficient magnitude is at least 0.45 of the total energy,
- the strongest line energy is at least 12x the median of the profile, and
- both halves of the frame agree on the phase within 0.06 pitch.

These checks keep a single organism, a bubble edge or a blurred frame from
moving the position.

## Dead reckoning

`track.Tracker` measures the motion between consecutive frames by phase
correlation at half resolution (320x256), after a high pass removes vignetting
and uneven lighting. The peak search covers a 0.45 pitch radius around the
previous velocity. A parabola fit on each axis then refines the peak to
subpixel. I do not trust peaks below 0.05. After three in a row, the position
is marked as lost.

Dust on the sensor and marks on the camera optics do not move with the slide
and pull the correlation towards zero motion. To remove them, the tracker keeps
a slow exponential average of the high-passed frame that only updates while the
stage is moving, and subtracts it before correlating. Anything on the slide
averages out over that time, leaving only the dust in the average. On the
simulator with 25 dust specks, motion-only drift stays within 1.3x of a clean
run.

## Grid lock

After each motion update, `track.Tracker._snap` measures the line phase on both
axes and moves the position to the nearest value that matches the lines:

```text
correction = wrap(-phase - u, pitch)
```

I ignore corrections larger than 0.3 pitch, as either the motion estimate or
the line fix has to be wrong. A new tracker starts at an arbitrary position, so
the first line on each axis is accepted whatever correction it needs.

## Relocalization

While tracking in focus, the tracker stores a keyframe at 128x96 in float16 for
every half frame of travel, in an LRU of up to 1500 (about 36 MB). When the
position is lost, each new sharp frame is correlated against the 24 nearest
keyframes, within a reach that grows with the time spent lost. A match needs a
peak of at least 0.12. Since the ruling repeats every square, I reject a match
when a different place scores within 80% of the best peak.

## Focus gating

Focus is the variance of the Laplacian over the variance of the high-passed
frame, relative to the sharpest recent frame. Only frames with good motion
update that reference, so that a burst of bad frames (a bumped cable, a hand
over the light) cannot raise it. The coverage map and new keyframes only use
frames at 50% focus or better, since organisms cannot be counted in an out of
focus view.

## Square labels + anchoring

The tracker knows the position inside a square exactly but not which square it
started on. `position.Position` adds a whole-square offset that the user sets
once by typing the label of the square under the cross (`C12` is row C, column
12). When the readout and the view disagree, the arrow keys move that offset by
one square. In the simulator, the true start is known and the anchor is set
automatically.

## Counting rules

Each click is saved as a mark at its chamber position in um. A click of the
same kind within 6 um of an existing mark is refused, which catches the same
cell clicked again from a later view. A right click removes the nearest mark
within 15 um.

A mark belongs to the square its point falls in, with the usual hemocytometer
rule for cells on a line. A cell touching the top or left line of a square
counts for that square. If it touches the bottom or right line, it counts for
the next square. In code this is a 2 um shift of the boundary (`touch_um`)
before the floor. Fields use the same rule on the field frame. Partly scanned
squares are left out of the density until they are marked done (or the field is
finished).

## Densities + exact intervals

The density is the total count over the total volume of the finished squares or
fields (a Fuchs-Rosenthal square holds 0.0125 uL). For the interval, I used the
exact Garwood interval for a Poisson mean:

```text
lower = chi2.ppf(alpha / 2, 2n) / 2
upper = chi2.ppf(1 - alpha / 2, 2n + 2) / 2
```

`stats.py` solves it through the regularized incomplete gamma function and
bisection to avoid a SciPy dependency. The test table matches SciPy to within
1e-3.

The Poisson interval assumes a well mixed sample. `stats.dispersion` runs the
index of dispersion test on the per-square counts (variance over mean, against
chi-square with n - 1 degrees of freedom). A small p value means the organisms
are clumped (a badly mixed chamber, or colonies counted as single cells), in
which case the Poisson interval is too narrow. The report and the window both
flag it.

## Sampling plans

`coverage.random_squares` picks distinct squares and `coverage.random_fields`
picks non-overlapping field centres, uniform over the ruled area with the whole
field inside it. Both use a printed seed so that a plan can be repeated or
checked later. The window shows the next target with directions in squares or
um, and turns the cross green once the view is on it.

## Simulator

To measure the tracking error, I needed the true position for every frame.
`sim.Slide` renders a chamber view at any position with an exact answer. The
ruling comes from a lookup table of a bright core with dark edges, with triple
lines every 4 squares on a Fuchs-Rosenthal. Organisms and debris come from a
spatial hash of 100 um buckets seeded by position so that every view of the
same spot shows the same objects. Vignetting, sensor noise, defocus, motion
blur along the stage velocity and sensor dust are optional. A 640x512 frame
takes about 19 ms to render.

`sim.sweep` generates a hand-driven path from an Ornstein-Uhlenbeck velocity
(smooth but uneven knob turns), with pauses of 1 to 3 s and occasional fast
slews at 6x the normal speed.

## Accuracy

`gridlock bench` and `docs/figures.py` run the tracker over 3000 simulated
frames (200 s at 15 fps) and compare the result with the true path:

| Run | Median | 95th percentile | Max | Wrong square |
|---|---|---|---|---|
| Fuchs-Rosenthal, 1.05 um/px, grid lock | 1.1 um | 3.0 um | 77 um | 0% |
| Fuchs-Rosenthal, 1.05 um/px, motion only | 319 um | 610 um | 637 um | 70% |
| Sedgewick-Rafter, 2.6 um/px, grid lock | 3.3 um | 7.8 um | 177 um | 0.1% |

Most of the motion-only error comes from the slews, where motion blur and large
steps break the correlation. With the lock, the error stays at a few um. The
largest error was 77 um on one frame of a slew at about 1.2 mm/s, before the
next line fix corrected it. The view was then lost for 29 frames (2 s) until a
keyframe matched.

On a real capture, I panned a 400x320 window over a Fuchs-Rosenthal image by
known offsets, and gridlock tracked it to a median of 0.4 px (about 0.4 um).
This pan has no motion blur or noise beyond the capture's own. It shows that
the lines and debris of a real chamber are enough to lock onto. It does not
measure the accuracy of a live run.

## Performance + memory

On an M2 Max MacBook Pro, tracking a 640x512 frame takes about 6.3 ms. Of that,
3 ms goes to the two projections, about 1 ms to the phase correlation, and the
rest to focus and keyframes. Drawing the window adds about 5 ms. Camera frames
wider than 640 px are downscaled for analysis, and captures save the full
frame.

OpenCV's Cocoa window creates autoreleased objects that are only freed when an
Objective-C autorelease pool drains, leading to steady memory growth in a
Python loop. `app.run` pushes and pops a pool every frame, the same fix I used
in DinoCam. Over a 5 minute run of the live window on the simulator, memory
stayed between 250 and 270 MB.

I also ran the same frame and drawing code for 40,000 frames without the window
(44 min of 15 fps video, with a mark every 25 frames). Memory climbed from 225
MB to 295 MB over the first 15 minutes while the keyframe LRU and the
simulator's bucket cache filled up. Both caches have a size cap, so memory did
not grow after they filled. The run ended at 244 MB.

## Limitations

- Only chambers ruled as one uniform lattice are supported. The improved
  Neubauer mixes square sizes.
- Square labels follow the camera orientation. Since the angle is only known
  modulo 90 degrees, a camera mounted at 90 degrees rotates the labels.
- Fast slews (above about 1 mm/s at 10x) can lose the position for a couple of
  seconds until a known view comes back into focus.
- Calibration needs two ruled lines on one axis in view. At high magnification
  on a Sedgewick-Rafter (1 mm squares), calibrate on a zoomed out view first.
- The touching-line rule works on click positions, so a cell straddling a line
  counts by where it is clicked. Clicking the centre of the cell gives the
  usual rule.

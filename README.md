# gridlock (counting chamber position tracking)

Live position tracking for hand counts on a counting chamber. gridlock finds
the chamber's ruled lines in the microscope camera picture and uses them to
label the square in view as the user moves the stage by hand. Each clicked
organism is saved at its position on the chamber, so clicking it again from
another view does nothing. When the count is finished, gridlock gives the
density per mL with an exact Poisson interval.

![gridlock on a Fuchs-Rosenthal chamber](docs/images/live-window.jpg)

The map on the right shows the areas seen in focus (blue), the squares marked
done (green) and the current view (white). gridlock draws the square outline on
the live view from the tracked position, so the outline should sit on the ruled
lines when the lock is correct.

## Layout

| Path | Description |
|---|---|
| `gridlock/grid.py` | ruling: line energy profiles, angle and pitch calibration, line phase |
| `gridlock/track.py` | tracker: phase correlation snapped to the ruled lines, keyframe relocalization |
| `gridlock/position.py` | tracker pixels to chamber squares and um |
| `gridlock/session.py` | marks, done squares and fields, captures and the report, autosaved as CSV |
| `gridlock/stats.py` | exact Garwood intervals and the index of dispersion test |
| `gridlock/coverage.py` | coverage raster and seeded random square and field plans |
| `gridlock/chamber.py` | chamber geometry (Fuchs-Rosenthal, Sedgewick-Rafter, custom) |
| `gridlock/sources.py` | camera, video, Dino-Lite and simulator frame sources |
| `gridlock/sim.py` | simulated chamber views with known positions, for tests and the benchmark |
| `gridlock/app.py` | live window (OpenCV) |
| `gridlock/bench.py` | tracking error against the simulator |
| `docs/how-it-works.md` | tracking method, counting rules, accuracy and limitations |
| `docs/user-guide.md` | step-by-step guide for lab users |

## Building and running

gridlock needs Python 3.10 or newer, and only depends on
[NumPy](https://numpy.org) and [OpenCV](https://opencv.org):

```sh
python3 -m venv .venv
.venv/bin/pip install .
```

To try it without a microscope on a simulated Fuchs-Rosenthal chamber (moved
with `i` `j` `k` `l`):

```sh
.venv/bin/gridlock sim --drive
```

To count from the camera on the microscope:

```sh
.venv/bin/gridlock live
.venv/bin/gridlock live --chamber sedgewick-rafter --kinds ciliate,flagellate,diatom
.venv/bin/gridlock live --squares 10 --seed 42          # 10 random squares
.venv/bin/gridlock live --fields 10 --field-um 450      # 10 random 450 um fields
```

Each count is saved to a session folder (`sessions/<date>_<time>` by default).
The other commands read those folders or recorded videos:

```sh
.venv/bin/gridlock replay sweep.mp4          # same window on a recorded video
.venv/bin/gridlock report sessions/2026-11-30_141203
.venv/bin/gridlock plan --squares 10 --seed 42   # print a plan to count without the app
.venv/bin/gridlock bench                     # tracking error against the simulator
```

Options shared by `live`, `sim` and `replay`:

- `--chamber <name>`: `fuchs-rosenthal`, `sedgewick-rafter` or `custom`.
  Default: `fuchs-rosenthal`.
- `--pitch-um`, `--depth-um`, `--cols`, `--rows`: the ruling of a `custom`
  chamber.
- `--kinds <a,b,c>`: what is counted, selected with `1` to `9` in the window.
  Default: `cell`.
- `--squares <n>` or `--fields <n>`: a random plan of whole squares or of fixed
  fields. Fields also need `--field-um 450` or `--field-um 450x300`.
- `--seed <n>`: plan seed. A random one is picked and printed when left out.
- `--session <folder>`: session folder, reopened when it already exists.
- `--conf <0.95>`: interval confidence. Default: `0.95`.

`live` also takes `--camera <index>`, `--width` and `--height`, and
`--dinolite`. See `gridlock <command> --help` for details.

| Key | Action |
|---|---|
| click | mark an organism |
| right click | remove the nearest mark |
| `1` to `9` | which kind the next marks are |
| `d` | mark the current square done, or finish the current field |
| `u` | undo the last mark |
| `a` | type the square under the cross again |
| arrow keys | move the square readout by one square |
| `Space` or `c` | save the full frame with its position |
| `r` | write `report.txt` |
| `g` | find the grid again (after changing the magnification) |
| `o` | open the session folder |
| `q` or `Esc` | quit |

## Testing

```sh
.venv/bin/pip install pytest
.venv/bin/python -m pytest -q
```

The tests check the tracker against the simulator's ground truth and against
two real Fuchs-Rosenthal captures in `tests/data` (angle and pitch, and a pan
with known motion). The app tests step through the window logic frame by frame
with no window open, from calibration to a click on a simulated organism.

## CI

GitHub Actions (`.github/workflows/python.yml`) installs the package and runs
the tests on Ubuntu and macOS for Python 3.10 and 3.13, then runs a short
`gridlock bench` to show any drop in tracking accuracy in the log.

## Chambers

| Chamber | Square | Depth | Grid |
|---|---|---|---|
| `fuchs-rosenthal` | 250 um | 200 um | 16 x 16, triple lines every 4 |
| `sedgewick-rafter` | 1 mm | 1 mm | 50 x 20 |
| `custom` | `--pitch-um` | `--depth-um` | `--cols` x `--rows` |

The improved Neubauer is not supported, as its ruling mixes 1, 0.25, 0.2 and
0.05 mm squares with no single lattice to lock onto.

Squares are labelled with a row letter and a column number (`C12` is row 3,
column 12) in the camera's orientation. Since rows run down the camera image
and columns run to the right, a camera mounted at 90 degrees also rotates the
labels.

## Accuracy

![Tracking error against the simulator](docs/images/bench.png)

I made this figure with `docs/figures.py` from `gridlock.bench` (3000 frames
at 15 fps of a hand-driven path with pauses and fast slews):

| Run | Median | 95th percentile | Wrong square |
|---|---|---|---|
| Fuchs-Rosenthal, 1.05 um/px, grid lock | 1.1 um | 3.0 um | 0% |
| Fuchs-Rosenthal, 1.05 um/px, motion only | 319 um | 610 um | 70% |
| Sedgewick-Rafter, 2.6 um/px, grid lock | 3.3 um | 7.8 um | 0.1% |

Wrong square only counts frames whose centre is at least 5 um from a ruled
line. On a pan over a real Fuchs-Rosenthal capture the median error is 0.4 px.
On an M2 Max MacBook Pro, tracking takes about 6.3 ms per 640x512 frame.
Drawing the window adds about 5 ms.

## Session files

| File | Contents |
|---|---|
| `marks.csv` | `id`, `x_um`, `y_um`, `kind`, `t` for every mark |
| `done.csv` | finished squares, or finished fields with their centres |
| `captures.csv` | saved frames with position, square, focus and lock |
| `captures/` | the saved frames, full camera resolution |
| `session.json` | chamber, kinds, field size and plan seed |
| `report.txt` | densities per kind with intervals, written on `r` and on quit |

Positions are chamber um from the top-left corner of the ruled area. Each file
is rewritten in full on every change so that a crash loses at most the last
click.

## Dino-Lite cameras

Dino-Lites that show up as webcams work through `live`. The older AM413T/AM423X
family needs the userspace driver from
[DinoCam](https://github.com/ryanhohoho/dinocam). Put `dinolite.py` on
`PYTHONPATH` and run `gridlock live --dinolite`. The driver is GPL-2.0, so it
is not bundled here.

## License

MIT, see `LICENSE`.

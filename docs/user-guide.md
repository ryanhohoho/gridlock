# Counting With gridlock

These instructions are for counting organisms on a Fuchs-Rosenthal or
Sedgewick-Rafter chamber with a camera on the microscope. gridlock tracks which
square is in view while the stage is moved by hand. Each clicked organism is
saved at its position on the chamber, and the density per mL is given at the
end of the count. It replaces the paper tally sheet and keeps track of the
current square.

## Part 1. Ensure This Is the Right Setup

- A microscope with a camera that shows up on the computer, either an eyepiece
  camera or a camera port. Dino-Lite AM423X eyepiece cameras need DinoCam's
  driver (see the read me).
- A Fuchs-Rosenthal chamber (16 x 16 squares of 0.25 mm) or a Sedgewick-Rafter
  chamber (50 x 20 squares of 1 mm). The improved Neubauer is NOT supported.
- A 10x objective for a Fuchs-Rosenthal, or 4x to 10x for a Sedgewick-Rafter.
  The view needs at least two ruled lines across it.
- A Mac, Windows or Linux computer with Python 3.10 or newer.

## Part 2. Installing gridlock

1. Download the code from the
   [gridlock page](https://github.com/ryanhohoho/gridlock) (**Code**, then
   **Download ZIP**) and unzip it.
2. Open a terminal in the unzipped **gridlock** folder.
3. Run these two lines:

   ```sh
   python3 -m venv .venv
   .venv/bin/pip install .
   ```

4. (Optional) Run `.venv/bin/gridlock sim --drive` to try it on a simulated
   chamber first. Move with **I** **J** **K** **L**, and **,** and **.** change
   the focus.

## Part 3. Starting a Count

1. Load the chamber and put it on the stage with the ruled area in view.
2. Plug in the camera and wait about 5 seconds so the computer can detect it.
3. Run one of these, depending on the chamber and what is being counted:

   ```sh
   .venv/bin/gridlock live
   .venv/bin/gridlock live --chamber sedgewick-rafter
   .venv/bin/gridlock live --kinds ciliate,flagellate,diatom
   ```

4. The gridlock window should open after a few seconds with the live picture
   on the left and a map of the chamber on the right.

By default, gridlock uses the first camera on the computer. If the picture is
from the wrong camera (for example the laptop's own webcam), quit and add
`--camera 1`.

## Part 4. Grid Calibration and Anchoring

1. Focus on the ruled lines and hold the stage still. The top line of the
   window will say "looking for the ruled grid".
2. A message with the scale (um/px) should appear at the bottom after 1 to 2
   seconds, once gridlock finds the grid.
3. Move the stage slightly over a line crossing if asked, so that both
   directions lock.
4. Type the label of the square under the yellow cross, then press **Enter**.
   Labels are a row letter then a column number, with A1 at the top left of the
   ruled area as seen in the picture. Press **Enter** on its own when starting
   on A1.
5. The top line now shows the square, its position in um, and the lock. A
   white outline is drawn around the current square.

> **Tip:** The white outline should sit right on the ruled lines. If it is one
> square off, press the arrow keys to move the readout by one square.

## Part 5. Marking Organisms

1. Click on each organism in the picture. A coloured circle stays on it while
   the stage moves.
2. Press **1** to **9** to switch which kind the next clicks are, if gridlock
   was started with `--kinds`. The top line displays the current kind.
3. Right click on a circle to remove it, or press **U** to undo the last one.

Clicking an organism that is already marked does nothing, so every organism in
each view can be clicked without counting anything twice.

## Part 6. Finishing Squares and Fields

1. Count every organism in the current square, including ones touching its top
   and left lines, and NOT the ones touching its bottom and right lines.
2. Press **D**. The square turns green on the map and the outline turns
   green.
3. Move to the next square and repeat. Press **D** again on a green square if
   it was marked by mistake.

Only squares marked done are used for the density, so a half-counted square
never changes the result.

## Part 7. Random Sampling Plans

Counting randomly chosen squares or fields avoids picking the busy-looking
ones. gridlock picks them and displays directions to each one.

1. Start with a plan, for example 10 random squares:

   ```sh
   .venv/bin/gridlock live --squares 10
   ```

   For fixed-size fields instead of squares (here 450 um):

   ```sh
   .venv/bin/gridlock live --fields 10 --field-um 450
   ```

2. The bottom of the picture displays the next target and the directions to it,
   like "Next C12: 2 right, 1 up". Plan targets are outlined on the map, with
   the next one in yellow.
3. The cross turns green once the view reaches the target. Count it and press
   **D**.
4. For fields, count only inside the yellow frame drawn on the picture.

The terminal prints the plan's seed when gridlock starts. Write it in the lab
notebook, as `--seed` with that number gives the same plan again.

## Part 8. Reports and Session Files

1. Press **R** at any time to write the report. The right side of the window
   always displays the running count, density and interval.
2. Press **Q** to quit. The report is written again and printed in the
   terminal.

Every count is saved in its own folder inside **sessions**, named with the date
and time. Press **O** to open it.

- **report.txt** holds the density per mL for each kind with its 95%
  interval, and a warning if the counts look clumped.
- **marks.csv** holds every click with its position in um.
- **captures** holds pictures saved with **Space**, and **captures.csv** their
  positions.

To carry on a count later, start gridlock with `--session` and the folder
name, for example `--session sessions/2026-11-30_141203`.

## Hotkeys

| Key | Action |
|---|---|
| Click | Mark an organism |
| Right click | Remove the nearest mark |
| **1** to **9** | Kind of organism for the next clicks |
| **D** | Mark the current square done, or finish the current field |
| **U** | Undo the last mark |
| **Space** or **C** | Save the full picture with its position |
| **R** | Write the report |
| **A** | Type the current square again |
| Arrow keys | Move the square readout by one square |
| **G** | Find the grid again (after changing objectives) |
| **O** | Open the session folder |
| **Q** or **Esc** | Quit and write the report |

## Common Issues

| Problem | What to do |
|---|---|
| "No camera at index 0" | Check the camera cable, wait 5 seconds and start again. Try `--camera 1` if the computer has more than one camera. |
| It stays on "looking for the ruled grid" | Focus on the lines, not the organisms. Turn the light down if the lines look washed out. Use a lower objective if fewer than two lines are in view. |
| The square label is one square off | Press the arrow keys until the label matches, or press **A** and type the square again. |
| The top line says "lost" | Move back over a square that was already viewed and hold still. The position should come back within a second or two. |
| "Out of focus, coverage paused" | Refocus. Marks still work, although the map only fills in from sharp views. |
| Circles are not on the organisms after moving | The lock is wrong. Press **G**, wait for the grid, and type the current square again. |
| Pressing keys does nothing | Click once on the picture so the gridlock window is selected. |
| The report says "clumped" | Mix the sample well before loading the chamber, and count more squares. |
| Changed objectives | Press **G** so that gridlock measures the new scale, then type the current square. |

Please be advised that moving the stage very fast (a full square in a fraction
of a second) can lose the position. The position should recover after slowing
down and passing over a square that was already viewed. Since the squares are
labelled as seen in the camera picture, a camera turned sideways also turns the
labels.

For support, please [open an issue](https://github.com/ryanhohoho/gridlock/issues)
on GitHub.

Hope the tool works well in the lab!

Ryan Ho

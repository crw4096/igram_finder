# igram_finder

This Python script is intended to be used with the DFTFringe program. It will automatically find the
circular mirror aperture in an interferogram photograph. It writes an outline file (ending in
`.oln`) readable by DFTFringe, which will then make it much easier for the DFTFringe user when
processing many interferogram images. The script then removes the drudgery of finding and checking
each image in the process of getting a mirror's best surface error measurement.

# Bath Interferometry

The Bath interferometer is a relatively inexpensive interferometry tool for measuring the surface
error of an astronomical mirror. (There may be other uses of the Bath interferometer, but that is
the primary use.) Compared to a Laser Unequal Path Interferometer (LUPI), it is more laborious, but
the LUPI requires a much more expensive setup, including an extremely stable optical bench, a laser
with a long spatial coherence and some precision reference optics.

On the other hand, the Bath interferometer can use a cheap laser pointer laser and other inexpensive
components. The tradeoff is that one ends up needing to take many interferogram images, then
processing them with [DFTFringe](https://github.com/githubdoe/DFTFringe/releases). In that
processing step, I have found that selecting the mirror outline in the image for *every single
image* is one of the more tedious aspects. Therefore, a program that could do that for me would be
very useful. More Bath links: [GR Store Bath](http://gr5.org/bath/), [Setting up and using a Bath
Interferometer](https://www.youtube.com/watch?v=-C6UvLoBQEs)

# The Script

`igram_finder` automatically locates the circular mirror aperture in Bath interferogram JPEG images
and writes the result as a DFTFringe `.oln` outline file.

Typical accuracy on Canon DSLR images (6000 × 4000), measured against hand-placed outlines: mean
center error ~1.5 px, mean radius error ~1.3 px, and within one session the radius repeats from
frame to frame to ~0.2 px.  Processing time is ~0.5 s/image.  See `ALGORITHM.md` for a full
description of the detection pipeline, and `PROJECT_HISTORY.md` for how it was developed.

The script was entirely "vibe-coded" using Claude Code and many instructions by me, Charles Wright.

---

## Scripts

| Script                 | Purpose |
|------------------------|---------|
| `igram_finder.py`      | Detect mirror aperture and write `.oln` files for a directory of JPEGs |
| `igram_finder_qt.py`   | Qt (PySide6) GUI — add directories, set options, run the detector, and inspect results in a zoomable full-resolution preview |
| `igram_finder_gui.py`  | Original Tkinter GUI (deprecated) — same controls, fixed-size preview |
| `igram_eval.py`        | Walk a directory tree, compare detections against hand-placed ground-truth `.oln` files, and report accuracy |

---

## Requirements

- Python 3.10 or later
- [OpenCV](https://pypi.org/project/opencv-python/) (`cv2`)
- [NumPy](https://numpy.org/)
- [SciPy](https://scipy.org/) (for `scipy.ndimage.uniform_filter`)
- [PySide6](https://pypi.org/project/PySide6-Essentials/) (`PySide6-Essentials`) — Qt GUI only
- [Pillow](https://python-pillow.org/) (`PIL` / `ImageTk`) — Tkinter GUI only

---

## Setup: creating a virtual environment

```bash
# 1. Create the venv (once).  Name it `venv` if you want to use ./run_gui.sh,
#    which looks for it there.
python3 -m venv venv

# 2. Activate it
#    Linux / macOS:
source venv/bin/activate
#    Windows (PowerShell):
venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install opencv-python numpy scipy pillow PySide6-Essentials
```

On Linux, Qt 6 also needs the system package `libxcb-cursor0` (Debian/Ubuntu:
`sudo apt install libxcb-cursor0`) to open a window.

To leave the venv when you're done:

```bash
deactivate
```

### Saving and restoring the exact versions

If you want to pin the exact versions currently in use:

```bash
pip freeze > requirements.txt
```

To recreate the environment elsewhere:

```bash
pip install -r requirements.txt
```

This is not recommended for normal users, as there can be version conflicts. Just install the
dependencies listed above and you should be good.

---

## Building a stand-alone Windows executable

The GUI can be packaged as a single `igram_finder.exe` that runs on a Windows machine
with no Python installed.  This is done with [PyInstaller](https://pyinstaller.org/),
**on Windows** — PyInstaller does not cross-compile, so building on Linux gives you a
Linux binary, not an `.exe`.

```powershell
# 1. Create and activate a venv with the Python you want to ship
#    (64-bit CPython 3.13 was used for the last build)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install the runtime dependencies, plus PyInstaller itself
pip install -r requirements.txt
pip install pyinstaller

# 3. Build: one file, no console window, named igram_finder.exe
pyinstaller --onefile --windowed --name igram_finder igram_finder_gui.py
```

For the Qt GUI, build `igram_finder_qt.py` instead.  PyInstaller has built-in
support for PySide6, so the command is otherwise the same.  Expect a larger
`.exe`, since the Qt libraries are bundled.  (The Qt build has not yet been
tried on Windows.)

The result is `dist\igram_finder.exe` (~100 MB).  `build\` and the generated
`igram_finder.spec` are intermediates and can be deleted.

Notes:

- `--windowed` (a.k.a. `--noconsole`) suppresses the console window that would
  otherwise sit behind the Tkinter GUI.  Leave it off while debugging a build —
  without a console you lose tracebacks and anything written to stdout.
- `igram_finder.py` does not need to be named on the command line.  PyInstaller
  follows the `from igram_finder import ...` in `igram_finder_gui.py` and bundles it
  automatically, along with tkinter, OpenCV, NumPy, SciPy and Pillow.  No
  `--hidden-import` or `--add-data` is required.
- The size comes almost entirely from the dependencies: `cv2.pyd` is ~86 MB, the
  OpenCV FFmpeg DLL ~31 MB, and OpenBLAS is bundled twice (once for NumPy, once for
  SciPy) at ~20 MB each.
- `--onefile` unpacks all of that into a temporary directory on every launch, so the
  first start takes a few seconds.  Use `--onedir` instead if you would rather ship a
  zipped folder that starts quickly.
- Add `--icon myicon.ico` to replace PyInstaller's default icon.

The last release (2026-07-13) was built this way against the pinned versions in
`requirements.txt`, then distributed as a zip containing `igram_finder.exe`,
`README.md`, `ALGORITHM.md` and `LICENSE`.

---

## GUI

### Qt GUI (recommended)

```bash
./run_gui.sh
```

or manually:

```bash
source venv/bin/activate
python igram_finder_qt.py
```

`run_gui.sh` starts the Qt GUI by default.  To use the old Tkinter GUI instead,
change `GUI=qt` to `GUI=tk` near the top of the script, or for a single run:
`IGRAM_GUI=tk ./run_gui.sh`.

The layout matches the Tkinter GUI below: directories, options, Run/Cancel
with a progress bar, and the log on the left, with the image list and preview
on the right.  Tick or untick an image (click its box, press Space, or
double-click it) to include or exclude it from a run.  The arrow keys step
through the list.

The preview shows the image at full resolution with the outline (green), any
central hole (yellow) and spot regions (red) drawn on top:

- **Mouse wheel** zooms about the cursor, **drag** pans, **double-click** fits
  the outline again.  The **Fit outline / Fit image / 1:1** buttons do the same,
  and the current zoom is shown next to them (100 % = one image pixel per
  screen pixel).
- The panes can be resized by dragging the dotted grip bars between them.
- Above 2× zoom, individual pixels are shown unsmoothed, so you can check
  exactly where the outline crosses the edge.
- If you zoom in by hand, that view is kept as you step through the images, so
  one stretch of edge can be compared across a whole session.
- The readout at the top right shows the cursor position in image pixels and
  its distance outside (+) or inside (−) the outline.

It shares the "last directory" setting with the Tkinter GUI.

### Tkinter GUI (deprecated)

`igram_finder_gui.py` is the original point-and-click interface.  It is kept
for now but will be removed once the Qt GUI has fully replaced it.  Launch it
with `IGRAM_GUI=tk ./run_gui.sh` (`run_gui.sh` expects the virtual environment
in `venv/` next to the scripts), or manually:

```bash
source venv/bin/activate
python igram_finder_gui.py
```

The left panel lets you add/remove directories, set all detection options
(including `--center-hole` and `--ellipse`), and start or cancel a run.  The
right panel lists every image with a status symbol (`[✓]` ok, `[~]` low-fringe,
`[!]` failed, `[S]` skipped) — click any entry to see a cropped preview of the
detected outline (green circle or ellipse), any central hole (yellow) and any
spot regions (red). Double click to de-select it.

---

## Usage

`igram_finder` takes a directory containing interferogram images ("igrams") in JPG format. These
igrams should have a large X or Y tilt so there are many (30-40) fringes. If not, `igram_finder`
won't work so well, and to be honest, neither will DFTFringe.

### Detect and write `.oln` files

```bash
python igram_finder.py <directory>
```

Common options:

| Option          | Default | Description     |
|-----------------|---------|-----------------|
| `--force`       |   off   | Overwrite existing `.oln` files |
| `--dry-run`     |   off   | Detect and print results without writing |
| `--compare`     |   off   | Compare against existing `.oln` files (for testing) |
| `--re-look`     |   off   | Second pass: use session consensus to fix outlier detections |
| `--scale N`     |   4     | Downsample factor (4 = quarter resolution) |
| `--threshold N` |   20    | Brightness threshold for outer-envelope detection (0–255) |
| `--jump-warn N` |   50    | Warn if circle centre moves > N px between frames |
| `--no-spots`    |   off   | Disable bright internal-reflection spot detection (on by default) |
| `--spot-threshold F` | 0.35 | Brightness excess over local background to flag a spot (lower = more sensitive) |
| `--center-hole` |   off   | Mirror has a central hole: detect it and write it as the `.oln` inside outline |
| `--ellipse`     |   off   | Fit an axis-aligned ellipse instead of a circle (`radius_x` ≠ `radius_y`) |

Example:

```bash
python igram_finder.py igrams/AT8IN/2024-08-26-3.3V-8X-low-tilt/00-North-up
python igram_finder.py igrams/200mm-f6/2023-06-27/90-CW --re-look
```

The `fringe=X.XX` value printed for each image is the fringe visibility score
(higher = more fringes = more reliable detection).  Images marked
`[low-fringe]` are near-zero tilt and may not be suitable for DFTFringe.

The `--re-look` option causes `igram_finder` to go back and re-look all the igrams it analyzed to
see if they all fall into a consistent range. The assumption is that all the igrams in the
subdirectory were obtained without moving the mirror, so the igram circle should be the same within
a couple of pixels in each image. The first image is a "cold start", while subsequent images rely on
this first estimate. Since the cold-start estimate might not be as good as later estimates, we redo
the whole stack again and make corrections if the re-estimate is significantly different. This takes
very little time.

The `--compare` option assumes there are existing `.oln` files present. For this command to be
useful, these existing `.oln` files should have been created by a person finding the igram circle
themselves. If done correctly, these outlines can be considered as "ground truth", and `--compare`
shows how well `igram_finder` has done in comparison.

By default `igram_finder` also looks for **bright internal-reflection spots** inside the mirror —
compact bright glows caused by a stray reflection somewhere in the optical system, which corrupt the
wavefront if left in. Any it finds are written as polygon `regions` in the `.oln` so DFTFringe
ignores those pixels. A spot is flagged where the fringe-suppressed brightness rises above the
smooth local background by at least `--spot-threshold` (a fraction, default `0.35` = 35 %). Bright
damaging spots sit well above this; lower the threshold to also catch fainter ones (at some risk of
false positives), or use `--no-spots` to turn the feature off. Because a reflection is fixed in the
optical system, each frame's search is seeded from the previous frame's spots, so a spot that dims
slightly between frames is still caught. Spot detection is skipped/unreliable on near-zero-tilt
`[low-fringe]` images, which DFTFringe does not process anyway.

#### Mirrors with a central hole

For a perforated mirror, add `--center-hole` (or tick the box in the GUI).
The hole is found as the fringe-free disc in the middle of the mirror — it does
not need to be darker than the mirror — and is written as the `.oln`
`inside_outline` so DFTFringe excludes it.  If no hole is found, a warning is
printed and the inside outline is left empty.  The circle is placed on the edge
of the fringes; if you prefer to mask the first partial fringe as well, enlarge
it by a few pixels in DFTFringe.

#### Sub-pixel outlines and ellipses

After the quarter-resolution search, the outline is refined at full resolution
to sub-pixel precision.  The circle is fitted to the average brightness step
around the edge, with outliers rejected.  `--ellipse` fits an
axis-aligned ellipse instead, for images where the mirror appears slightly
elliptical (e.g. camera not square to the mirror).  The `.oln` format has no
rotation angle, so a tilted ellipse can only be approximated.

#### Images the detector will not handle

The detector assumes the illuminated area around the mirror is dark, or at
least free of fringes.  It does not handle images where the mirror is a small fringed
disc inside a much larger lit field full of speckle, flare or diffraction rings
(see `ALGORITHM.md` → *Known limitations*).  Retake those images with less
stray light rather than outlining them automatically.

### Evaluate accuracy across a dataset tree

```bash
python igram_eval.py [root_dir]
```

`igram_eval.py` walks `root_dir` (default: `igrams/`), finds every JPEG that
has a matching hand-placed `.oln` file, runs the detector, and reports
per-image and per-dataset accuracy.

Common options:

| Option               | Default | Description |
|----------------------|---------|-------------|
| `--verbose` / `-v`   | off     | Print per-image detection details |
| `--summary-only`     | off     | Skip per-directory listing |
| `--scale N`          | 4       | Downsample factor |
| `--threshold N`      | 20      | Brightness threshold |
| `--overexp-thresh T` | 0.10    | Flag images with ≥ T fraction of saturated pixels |
| `--no-chain`         | off     | Detect each image independently (for directories of unrelated mirrors) |

When a ground-truth `.oln` has a real central hole, `igram_eval.py` turns on
hole detection for that image and reports the hole's Δcenter / Δr as well.

---

## Output format

Detection results are written as DFTFringe `.oln` JSON files alongside the
source JPEG:

```json
{
    "dft_filter_radius": 25,
    "inside_outline":  { "center_x": -1, "center_y": -1, "radius_x": 0, "radius_y": 0 },
    "outside_outline": { "center_x": 2847.3, "center_y": 1992.1, "radius_x": 831.7, "radius_y": 831.7 },
    "regions": [
        [ { "x": 3120, "y": 2024 }, { "x": 3172, "y": 2090 }, { "x": 3128, "y": 2092 } ]
    ]
}
```

All coordinates are in full-resolution pixels, origin at the top-left corner
(standard image convention, which DFTFringe uses).

`regions` is a list of polygons marking bright internal-reflection spots for
DFTFringe to ignore; each polygon is a list of `{ "x", "y" }` vertices. It is
empty when no spots are found (or when `--no-spots` is used).

---

## Algorithm overview

See `ALGORITHM.md` for a full explanation.  In brief:

1. **Outer envelope** — brightness threshold + largest contour gives a mask
   bounding the illuminated area.
2. **Variance mask** — local variance identifies the fringe region (fringes
   have high spatial-frequency content); Otsu threshold + morphological
   closing produces a filled mirror-shaped binary mask.
3. **RANSAC circle fit** — robust to asymmetric fringe coverage.
4. **Radial gradient refinement** — snaps the circle to the actual mirror edge
   by finding the steepest brightness drop at each of 720 radial angles
   (at quarter resolution, so to within a few pixels).
5. **Sub-pixel refinement** — at full resolution, rays across the edge are
   averaged over short arcs to cancel the fringes, and a box-step detector
   places the edge to sub-pixel precision; a robust circle (or, with
   `--ellipse`, ellipse) fit gives the outline.  Within a session the radius
   now repeats to ~0.2 px.
6. **Central hole** (`--center-hole`) — the fringe-free disc of a perforated
   mirror, found from the drop in fringe modulation.
7. **Bright-spot detection** — a fringe-suppressing blur minus a smooth
   background (large morphological opening) isolates compact bright
   internal-reflection glows; blobs whose excess exceeds `--spot-threshold` of
   the local background, after area and count sanity filters, become `regions`.

Optional fallbacks handle edge cases: outer-ring latch (Stage 3 grabs the
illumination envelope, arbitrated against the first pass when the mirror fills
the envelope), prev-circle mismatch (Stage 4 jumps > 10 % between
frames), and the `--re-look` second pass (session consensus re-anchors
outliers within a 20–80 px window).

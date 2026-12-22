# scan_plan

Desktop GUI for planning local tomography scans inside a larger sample.

At a nano-imaging beamline the field of view of one scan is a cylinder far smaller than the sample. Before a beamtime we take a low-resolution overview (prescan), mark the regions we want at high resolution, and then need motor positions for every scan. `scan_plan` does the steps in between:

- shows the prescan volume in 3D and fills the marked regions with scan cylinders
- registers the prescan to the instrument frame from a few matched points
- writes the motor positions for the beamline, plus files to check the plan in Fiji and WebKnossos

It is used at ESRF ID16A, and the instrument constants are kept in a separate JSON file so they can be adapted.

## Installation

Requires Python >= 3.10 and scipy >= 1.15 (for `scipy.spatial.transform.RigidTransform`).

Recommended setup with conda:

```bash
conda create -n scan_plan python=3.13 -y
conda activate scan_plan
pip install -e .
```

## Workflow

### 1. Prepare bounding boxes

Choose one of two paths to define regions of interest (ROIs) in your prescan volume:

**WebKnossos path:**

1. Upload prescan volume to WebKnossos
2. Draw bounding boxes around regions of interest
3. Export the annotation and load the .nml file into scan_planner via the **Load NML** button\
**OR** Copy-paste the bounding boxes' coordinates from WebKnossos directly to the scan_planner application.

**Fiji / manual path:**

1. Open the prescan volume in Fiji (or any image viewer)
2. Identify bounding box coordinates manually as `x, y, z, w, h, d` (top-left corner + dimensions in pixels)
3. Enter each ROI directly in the scan_planner UI text field and click **Add**

**No pre-scan (Using an ID16A scan as prescan):**

One can use an ID16A overview tomogram/fasttomo as the prescan volume instead of a separate pre-beamtime overview scan. In this case, the prescan and refscan coordinate systems are already identical. Follow the same workflow (bounding boxes, grid adjustment, export), and at the registration phase leave the table filled with zeros.

### 2. Configure and launch scan_planner

1. Edit your JSON config file (see [Configuration](#configuration)):
   - Set `volume_path` to your prescan TIFF/RAW volume
   - Set pixel sizes (`prescan_pixel_size_xy`, `prescan_z_step`, `scan_pixel_size`)
   - Optionally pre-define `rois` in the config, or load them at runtime
2. Launch the GUI:
   ```bash
   scan_planner                         # uses ./scan_plan_config.json
   scan_planner my_config.json          # explicit config path
   scan_planner my_config.json --debug  # verbose logging
   ```

### 3. Adjust cylinder grid

1. Select a **Fill Mode** (Strict / Center / Coverage)
2. Use the **Shift Bounding Boxes** controls to nudge ROIs if needed
3. Toggle individual cylinders on/off in the **Auto Grid Cylinders** list
4. Add manual cylinders if needed via the **Manual Cylinders** section

### 4. Register coordinates

1. Click **REGISTER COORDINATES** to open the Registration Dialog
2. Enter matching point pairs (prescan pixels ↔ refscan pixels or motor coords):
   - **Paste Clipboard** — paste 6-column data (prescan X Y Z, refscan X Y Z)
   - **Load File** — load a previously saved `_match_pairs.txt` file
   - Or enter values manually in the tables
3. Set the machine reference parameters (su, sv, sz, pixel sizes)
4. Click **Calculate & Verify Models** to fit both SVD and Optimizer models
5. Review per-point errors in the Results tab (see [Reading the Errors](#reading-the-errors)).
   Both models automatically test for X-flip (mirrored axis) and select the
   best variant. If match points are nearly collinear, a warning is displayed
   about poorly constrained rotation.
6. Click **SAVE MACHINE COORDINATES** to export all output files

## Configuration

The JSON config file controls volume loading and scan parameters. If the
config file does not exist at the specified path, a default is auto-generated.
See [`scan_plan_config.example.json`](scan_plan_config.example.json) for a
full annotated template.

### Core Settings

| Key                    | Type     | Description                              |
|------------------------|----------|------------------------------------------|
| `volume_path`          | string   | Path to .tif/.tiff/.raw/.vol volume      |
| `binning`              | int      | Binning of the volume file (see below)   |
| `raw_dims`             | [x,y,z]  | Volume dimensions (for .raw/.vol)        |
| `raw_dtype`            | string   | Data type (e.g. `"float32"`)             |
| `raw_header_bytes`     | int      | Header offset in raw files               |
| `prescan_pixel_size_xy`| number   | Prescan pixel size in nm (XY)            |
| `prescan_z_step`       | number   | Prescan Z step size in nm                |
| `scan_pixel_size`      | number   | Target scan pixel size in nm             |
| `rois`                 | array    | Pre-defined ROI bounding boxes           |

`binning` only changes how the volume is displayed. Use it when `volume_path` holds a binned copy of the prescan, for example to load faster. `prescan_pixel_size_xy` and `prescan_z_step` stay at the unbinned values, and so do the coordinates of ROIs, match points and every export. The app assumes the same binning on all three axes. The startup wizard shows a **Check** line with the file voxel size, the unbinned volume and the field of view that follow from your entries. If the field of view does not match the sample, a pixel size, the binning or the dimensions is wrong.

### Instrument Defaults

Optics parameters (`beam_pitch_rad`, `optics_pixel_size_um`, `z12`, `sx0_mm`,
`rotation_offset_deg`) and motor travel limits (`su`, `sv`, `sz`) are bundled
in `instrument_defaults.json` inside the package. These are ID16A-specific
constants and are not included in the user config file.

On first run, `instrument_defaults.json` is copied next to your config file
(in the working directory) so you can tweak per-session values without
touching the package. Delete the local copy to regenerate a fresh one from
the package defaults. Values are merged into the config at startup; user
config values take precedence if present.

## Motor Coordinate Registration

In the Registration Dialog, the right-table mode can be switched between **Refscan Pixels** (default) and **Motor Coordinates (su/sv/sz)**. Motor coordinate mode is useful when you identify features directly on the physical sample by moving the stage and recording su/sv/sz motor positions, without performing a refscan. The motor coordinates are automatically converted to virtual refscan pixel equivalents before fitting.

## Reading the Errors

Errors are given in µm and in **vx**, the coarsest voxel among prescan XY, prescan Z step and refscan pixel size (usually the prescan voxel). A feature can be clicked to about one voxel, so a correct pair should agree within about 1 vx.

| Colour | Error | Meaning |
|---|---|---|
| green | up to 1 vx | within clicking precision |
| amber, `!` | 1 to 2 vx | worth a second look |
| red, `!!` | above 2 vx | likely a mis-picked pair, or the sample moved or deformed |

- **Consistency Matrix** (Input tab) compares each pairwise distance between the two volumes before any fit. Rigid motion keeps distances, so a mis-picked point shows as a red row and column, and the line under the matrix names it. When most pairs are red, suspect a wrong pixel size or Z step, not the points.
- **Per-Point Analysis** (Results tab) gives each pair's error after the fit. The fit spreads one bad pair over the others, so use the matrix to find the culprit.
- **Cylinder Motor Positions** lists su/sv/sz for each active cylinder at **Final Pixel Size**. Red cells exceed the motor travel limits.

Prescan coordinates are unbinned pixels in X and Y and slices in Z. Registration scales Z by `prescan_z_step`, so anisotropic prescans register correctly.

## Checking Where Scans Land

The reverse direction works too. Given su/sv/sz positions that already exist (for example, scans already taken), the app shows where they fall in the prescan volume.

1. Open **REGISTER COORDINATES**, enter the refscan 0 position (su, sv, sz) and pixel size, load the match points (e.g. the beamtime's `_match_pairs.txt`), and click **Calculate & Verify Models**.
2. In the Results tab, click **SHOW MACHINE COORDINATES IN VOLUME** and pick a text file with one row per scan:

   ```
   #su sv sz pixel_size tomo_n
   -0.0330 -0.6511 -1.086 100 3000
   ```

   `su sv sz` are in mm and `pixel_size` is in nm. Further columns such as `tomo_n` are ignored, and lines starting with `#` are skipped. Without a `pixel_size` column (e.g. a file written by **SAVE MACHINE COORDINATES**), every row uses **Final Pixel Size**.

Each row is converted at its own pixel size, because the sz beam-pitch correction depends on it. The positions use the model selected in the Results tab and are added as manual cylinders (yellow, `M` labels). If all rows share one pixel size, the main window's scan resolution and **Final Pixel Size** switch to it, so the cylinders are drawn at the scanned size. Mixed pixel sizes keep the current resolution. Like any manual cylinder, they are included in later exports, so delete them before saving a new plan.

`_match_pairs.txt` does not store the refscan 0 su/sv/sz or pixel size, so re-enter those from the logbook.

## Output Files

When you click **SAVE MACHINE COORDINATES** in the Registration Dialog, four files are saved (assuming the chosen filename is `tiles_motor_coords.txt`):

| File | Description |
|------|-------------|
| `tiles_motor_coords.txt` | Motor positions (su, sv, sz) for each active cylinder — the primary output for the beamline control system |
| `tiles_motor_coords_fiji.txt` | Prescan pixel coordinates (x, y, z) with cylinder dimensions (D_std, H_std) — for verification in Fiji |
| `tiles_motor_coords_webknossos.nml` | WebKnossos NML with active cylinders as bounding boxes — for verification in WebKnossos |
| `tiles_motor_coords_match_pairs.txt` | Saved match point pairs (prescan ↔ refscan) — can be reloaded via the **Load File** button |

Additionally, the main window **EXPORT NML (TILES)** button exports two NML files with standard and expanded bounding boxes for all active cylinders (before coordinate registration).

## Running Tests

```bash
pip install -e ".[test]"   # install with test dependencies (pytest, etc.)
pytest
```

## Features

- 3D volume rendering with adjustable blending modes (Composite, MIP, MinIP, Average)
- Automatic cylinder grid generation with three fill modes: Strict, Center, Coverage
- Manual cylinder placement with bulk paste support
- ROI management from WebKnossos NML files or manual entry
- Coordinate registration with two models (SVD Kabsch and a SciPy optimizer), per-point errors, automatic X-flip detection and a warning for nearly collinear points
- Motor coordinate registration mode — match prescan pixels directly against su/sv/sz motor positions without a refscan
- NML export for standard and expanded bounding boxes
- Machine coordinate export with motor positions, Fiji-compatible coordinates, and WebKnossos NML bounding boxes
- Match point file loading — reload previously saved `_match_pairs.txt` files into the registration dialog
- Reverse mapping — show existing su/sv/sz scan positions as cylinders in the prescan volume

## License

Released under the [MIT License](LICENSE) — Copyright (c) 2026 Artem Vorobyev.

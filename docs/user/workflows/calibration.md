# Workflow: calibrate-photoelastimetry

Fit calibration profile values (`C`, `S_i_hat`, detector correction) from known-load image data. See [reference images](reference-images.md) for which dark/flat/blank frames to capture.

## Prerequisites

- Calibration input for each load step can be either:
  - a stack with shape `[H, W, n_wavelengths, 4]` (`.npy/.tiff/.tif`), or
  - a single raw frame (`.raw`) plus nearby `recordingMetadata.json`
- For raw-frame input:
  - metadata is auto-loaded from `recordingMetadata.json`
  - frame is demosaiced internally to `[H, W, 3, 4]` (RGB = `R, G1, B`)
- At least 4 load steps total:
  - at least 1 no-load step (`load ~= 0`)
  - at least 3 non-zero load steps
- Method-specific geometry:
  - `brazilian_disk`: `radius_mm`, `radius_px`, `center_px`
  - `coupon_test`: `gauge_roi_px`, `coupon_width_m`
- `center_px` is `[cx, cy]` in image pixel coordinates. For disk models, image rows increase downward but physical `Y` is treated as upward internally.

## Example Config (Brazilian disk)

```json
{
  method: "brazilian_disk",
  wavelengths: [650, 550, 450],
  thickness: 0.01,
  geometry: {
    radius_mm: 10.0,
    radius_px: 200,
    center_px: [256, 256],
    edge_margin_fraction: 0.9,
    contact_exclusion_fraction: 0.12
  },
  load_steps: [
    {load: 0.0, image_file: "calib/load_000.npy"},
    {load: 150.0, image_file: "calib/load_150.npy"},
    {load: 300.0, image_file: "calib/load_300.npy"},
    {load: 450.0, image_file: "calib/load_450.npy"}
  ],
  dark_frame_file: ["calib/dark_0.npy", "calib/dark_1.npy"],
  flat_frame_file: "calib/flat_unpolarised.npy",
  linear_blank_frame_file: "calib/blank_linear.npy",
  source_blank_frame_file: "calib/load_000.npy",
  source_blank_roi: [10, 60, 10, 60],
  fit: {S_i_hat: [0, 0, 1]},
  output_profile: "calib/profile.json5",
  output_report: "calib/report.md",
  output_diagnostics: "calib/diagnostics.npz"
}
```

## Command

```bash
calibrate-photoelastimetry calibration.json5
```

Interactive geometry setup:

```bash
calibrate-photoelastimetry calibration.json5 --interactive --save-config calib/calibration_updated.json
```

In interactive mode:

- `brazilian_disk`:
  - left-click multiple points on the disk circumference (at least 3)
  - a fitted circle overlay updates live as you add points
  - ROI overlay and `roi_pixels` count update live
  - right-click to undo the last point
  - click `Done` when the overlay circle matches (or `Reset` to start over)
  - `Done` is blocked if ROI would be empty for the current circle
- `coupon_test`: click top-left, then bottom-right corners of the gauge ROI

## Expected Outputs

- Calibration profile JSON5 (`output_profile`)
- Markdown report (`output_report`)
- Diagnostics archive (`output_diagnostics`)
- Diagnostics figure PNG (`<output_report stem>_fit.png`)

## Use the Profile in Inversion

```json
{
  input_filename: "experiment_stack.tiff",
  thickness: 0.01,
  calibration_file: "calib/profile.json5",
  output_filename: "recovered_stress.tiff"
}
```

`image-to-stress` fills missing `C`, `S_i_hat`, and `wavelengths` from the profile and applies its detector correction automatically. A per-channel `S_i_hat` measured from the source blank is used as-is.

## Common Failure Modes

- `Calibration requires at least 4 load_steps`:
  - add enough load steps
- `at least one no-load` / `at least three non-zero` errors:
  - rebalance load list
- `blank_frame_file has been split`:
  - use `flat_frame_file` for an unpolarised flat and `source_blank_frame_file` for the polarised blank
- Shape mismatch across calibration images:
  - make all load-step images exactly the same post-load shape
  - for raw inputs, ensure all captures share dimensions and pixel format
- Raw load step fails to decode:
  - verify `recordingMetadata.json` exists near each raw frame and includes valid pixel metadata

## Beginner Checklist

1. Start with one no-load frame and at least three non-zero load frames.
2. Verify all calibration inputs are the same capture geometry and dimensions.
3. Run once with `--interactive` to set geometry visually.
4. Check the diagnostics plot (`*_fit.png`):
   - measured vs synthetic maps should look qualitatively similar
   - residual maps should be small and structure-free in the ROI
5. If residuals are structured:
   - revisit geometry clicks
   - verify load magnitudes and thickness units
   - include dark, flat and source-blank reference frames if available

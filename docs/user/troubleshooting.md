# Troubleshooting

## image-to-stress

### Error: missing `C`, `thickness`, `wavelengths`, or `S_i_hat`

- Provide keys directly in JSON5, or provide `calibration_file` that contains them.

### Error: boundary file shape mismatch

- Boundary mask/value files must match the loaded image size exactly (`H x W`).

### Error: `Use either external_potential_file or external_potential_gradient, not both`

- Keep only one potential input mechanism.

### Error: deprecated solver configuration keys

- Remove `solver`, `global_solver`, and `global_mean_stress` keys.

### Stress values seem too low (underestimated)

- In disordered granular systems with fixed thickness, vector cancellation can reduce the measured retardation.
- Enable the disorder correction by adding a `correction` block to your JSON config:
  ```json
  "correction": {
    "enabled": true,
    "order_param": 0.5, // |m|: 0.0 (random) to 1.0 (aligned)
    "N": 10.0 // approx 1.5 * nu * H / d
  }
  ```
- Adjust `order_param` and `N` based on particle properties and expected transmission behavior.

## stress-to-image

### Error: missing stress map path

- Use `stress_filename` (or legacy `s_filename`).

### Error: `C` length mismatch

- `C` must be scalar or same length as wavelength count.

### Error: unsupported output extension

- Use `.tiff/.tif/.npy/.raw` for stacks or `.png/.jpg/.jpeg` for plots.

## demosaic-raw

### File size mismatch

- Verify width, height, dtype, and raw packing assumptions.
- If available, prefer `recordingMetadata.json` so pixel format and dimensions are read from capture metadata.

### Unsupported `pixelFormat`

- Use supported Bayer PFNC codes, or provide `--dtype` explicitly for manual decoding.

### Mode/input mismatch

- `Mode 'single' requires a .raw file input, not a directory`:
  - switch to `--mode average` or `--mode series` for recording folders.
- `Mode 'average' requires a directory input`:
  - pass a recording directory containing `0000000/frame*.raw`.

### Frame range selects no files

- If you see `No .raw files selected after applying frame range...`, loosen `--start/--stop/--step`.

## calibration

### Error: not enough load steps

- Need at least 4 total, with at least one near-zero load and three non-zero loads.

### Error: image stack shape mismatch

- Every calibration frame (all load steps, dark, flat, blanks) must have identical shape `[H, W, n_wavelengths, 4]`.
- If using raw load-step frames, they are first demosaiced to `[H, W, 3, 4]`; all steps must match after this conversion.

### Error: `blank_frame_file has been split`

- The old polarised-blank flat field divided out the source polarisation. Use `flat_frame_file` for an unpolarised flat and `source_blank_frame_file` for the polarised blank. See [reference images](workflows/reference-images.md).

### Warning: legacy polarised-blank flat field in profile

- Profiles from older versions still load, but re-run calibration with the split reference frames.

### Raw calibration input errors

- If a raw `image_file` fails with missing metadata, add/verify adjacent `recordingMetadata.json`.

### Interactive geometry does not open

- Ensure a GUI backend is available for matplotlib.
- In headless environments, set geometry manually in JSON instead of `--interactive`.

### Fit quality is poor for beginners

- Open the generated `*_fit.png` diagnostics plot and inspect residual maps inside the ROI.
- If residuals are large or structured, re-run with `--interactive` and re-pick geometry.

## General Debug Checklist

- Confirm all paths are relative to your current working directory (or use absolute paths).
- Verify data shape conventions before running the CLI.
- Run commands with `--help` to confirm flags and expected input format.

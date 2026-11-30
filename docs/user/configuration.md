# Configuration Reference

This is the canonical reference for CLI JSON5 parameters.

## Conventions

- Wavelengths accept meters or nanometers:
  - values `> 1e-6` are interpreted as nanometers and converted to meters
- `S_i_hat` can have length 2 or 3, or one row per wavelength channel:
  - `[S1_hat, S2_hat]` or `[S1_hat, S2_hat, S3_hat]`
  - `[[S1, S2, S3], [S1, S2, S3], [S1, S2, S3]]` (e.g. measured from a source blank)
- Stress map default order is `[sigma_xx, sigma_yy, sigma_xy]`
- Loaded polarimetric stacks use canonical analyzer order `[0, 45, 90, 135]` even when the camera raw/TIFF layout stores another physical order.
- Pixel coordinates use image order (`x` rightward, row index downward). Brazilian disk calibration converts row coordinates to physical `Y` upward internally.

## Parameter Precedence

### image-to-stress

- Input source: either `folderName` or `input_filename` is required
- If `calibration_file` is set:
  - missing `C`, `S_i_hat`, `wavelengths` are filled from the profile
  - its detector correction (dark offset, per-angle gain, analyser efficiency) is applied
- Detector correction starts from `optics_file`, else `calibration_file`. Each of `dark_field`, `flat_field`, `linear_blank` set directly replaces only its own part (offset, gains, analyser efficiency)
- `S_i_hat` precedence: measured in `blank_roi` > explicit `S_i_hat` > `optics_file` > `calibration_file`
- If `blank_roi` is set, `S_i_hat` is replaced by the per-channel state measured in that ROI (see [reference images](workflows/reference-images.md))
- For output path precedence:
  - if `output_filename` exists in JSON, it takes precedence over CLI `--output`

### stress-to-image

- Optional `p_filename` loads fallback parameters from a second JSON5 file
- Precedence order:
  1. explicit keys in current params
  2. fallback keys from `p_filename`
  3. calibration profile values (`C`, `S_i_hat`, `wavelengths`) if `calibration_file` is set

## image-to-stress Keys

Required (directly or via calibration):

- `thickness`
- `wavelengths`
- `C`
- `S_i_hat`
- plus one input source: `folderName` or `input_filename`

Common optional keys:

- `output_filename`
- `crop`: `[x1, x2, y1, y2]`
- `binning`
- `optics_file`: optics profile from `characterise-optics` (detector correction, measured `S_i_hat`)
- `dark_field`: dark reference stack path (or list, averaged); replaces only the offset of the optics/calibration correction
- `flat_field`: unpolarised-illumination stack path (or list) for per-angle gain; `flat_roi` optional
- `linear_blank`: linearly polarised blank (polariser in, quarter-wave plate out) for analyser efficiency; `linear_blank_roi` optional
- `blank_roi`: `[x1, x2, y1, y2]` particle-free ROI, before `crop` or `binning`, used to measure the incoming source state per channel
- `source_blank`: separate polarised blank to measure in `blank_roi` (defaults to the input image)
- `debug`

Seeding keys:

- `seeding.n_max`
- `seeding.sigma_max`

Disorder Correction keys:

Optional block `correction`:

- `correction.enabled`: boolean (default `false`)
- `correction.order_param`: float, [0, 1] (order parameter |m|)
- `correction.N`: float (number of grain encounters)
- `correction.d`: float (particle diameter, used to estimate N if N is missing)

Optimisation keys:

- `knot_spacing`
- `spline_degree`
- `boundary_mask_file`
- `boundary_values_files`
- `boundary_weight`
- `regularisation_weight` (alias `regularization_weight`)
- `regularisation_order`
- `external_potential_file`
- `external_potential_gradient` (`[dVdx, dVdy]`)
- `max_iterations`
- `tolerance`
- `verbose`
- `debug`

Not supported:

- `solver`
- `global_solver`
- `global_mean_stress`

## stress-to-image Keys

Required:

- `stress_filename` (legacy alias: `s_filename`)
- `thickness` (legacy alias: `t`)
- `wavelengths` (legacy alias: `lambda_light`)
- `C`

Optional:

- `S_i_hat`
- `calibration_file`
- `stress_order`: `xx_yy_xy` (default) or `xy_yy_xx` (legacy)
- `scattering`
- `output_filename`
- `p_filename` (fallback param file)

## demosaic-raw CLI Flags

- positional: `input_file`
- `--width` (default `4096`)
- `--height` (default `3000`)
- `--dtype` (`uint8` or `uint16`)
- `--output-prefix`
- `--format` (`tiff` or `png`)
- `--all` (recursive processing)
- `--mode` (`auto`, `single`, `average`, `series`)
- `--average-method` (`mean` or `median`)
- `--start` (frame start index, inclusive)
- `--stop` (frame stop index, exclusive)
- `--step` (frame stride, default `1`)

Notes:

- `--mode auto` chooses:
  - `single` for a `.raw` input file
  - `average` for a recording directory
- Recording directory mode expects `0000000/frame*.raw`.
- Metadata is auto-loaded from `recordingMetadata.json` when available.

## calibrate-photoelastimetry Keys

Required:

- `method`: `brazilian_disk` or `coupon_test`
- `wavelengths`
- `thickness`
- `geometry` (method-specific)
- `load_steps`

Method-specific required geometry:

- `brazilian_disk`: `radius_mm`, `radius_px`, `center_px`
- `coupon_test`: `gauge_roi_px`, `coupon_width_m`

For `brazilian_disk`, `center_px` is `[cx, cy]` in image pixel coordinates.

Common optional keys:

- `optics_file` (detector correction and measured `S_i_hat`; `fit.S_i_hat` then becomes optional)
- `dark_frame_file`, `flat_frame_file` (+ `flat_roi`), `linear_blank_frame_file` (+ `linear_blank_roi`), `source_blank_frame_file` (+ `source_blank_roi`); each file key accepts a path or a list of paths to average. `blank_frame_file` is no longer accepted; see [reference images](workflows/reference-images.md)
- `fit.max_points`, `fit.seed`, `fit.loss`, `fit.f_scale`, `fit.max_nfev`
- `fit.initial_C`, `fit.prior_weight`, `fit.c_relative_bounds`
- `output_profile`, `output_report`, `output_diagnostics`

Required fit key:

- `fit.S_i_hat` as an explicit 3-component fixed source state `[S1_hat, S2_hat, S3_hat]` (or one row per channel)

`fit.S_i_hat` is treated as a fixed source state during calibration; the
optimiser only fits `C`. Calibration does not provide a default `S_i_hat`.
When `source_blank_frame_file` is given, the per-channel state measured from it
is used instead, and `fit.S_i_hat` only sets the handedness.

Load step input notes:

- Each `load_steps[i].image_file` may be either:
  - a demosaiced stack (`[H, W, n_wavelengths, 4]`), or
  - a raw frame (`.raw`) with nearby `recordingMetadata.json`
- Raw calibration inputs are demosaiced internally to `[H, W, 3, 4]` using channels `R, G1, B`.

## calibrate-photoelastimetry CLI Flags

- positional: `json_filename`
- `--interactive` (launch click-based geometry wizard)
- `--save-config <path>` (write updated config after interactive geometry selection)

## characterise-optics Keys

- positional: `json_filename`
- `dark_frame_file`, `flat_frame_file` (+ `flat_roi`), `linear_blank_frame_file` (+ `linear_blank_roi`), `source_blank_frame_file` (+ `source_blank_roi`): each a path or list of paths (averaged); at least one is required
- `S_i_hat`: nominal source state (sign of S3 sets handedness); required with a source blank
- `output_profile` (default `optics_profile.json`), `output_report` (default `<profile stem>_report.md`)
- `provenance`: free-form dict copied into the profile (camera settings, notes)

See the [new camera or light guide](guides/new-setup.md).

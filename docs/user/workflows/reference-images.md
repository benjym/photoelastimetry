# Reference images: dark, flat and blanks

This page explains what each reference image corrects and why. For step-by-step
lab procedures, see the guides for [a new camera or light](../guides/new-setup.md)
and for [each experiment](../guides/per-experiment.md).

Raw polarisation-camera intensities combine three things that need different
corrections. Each comes from its own reference image.

| Correction | Reference | What it removes | Applied to |
|---|---|---|---|
| Dark offset | **dark** | camera black level | raw intensities |
| Per-angle gain | **flat** (unpolarised light) | different responses of the 0/45/90/135° pixels | raw intensities |
| Analyser efficiency `D` (optional) | **linear blank** | finite extinction ratio of the on-chip polarisers, which shrinks every measured S1, S2 by `D` | raw intensities (S0 unchanged, S1, S2 divided by `D`) |
| Incoming source state `S_i_hat` | **source blank** (full optics, no stress) | nothing is divided out; the measured state per colour is used in the forward model | the inversion |

!!! warning "Do not flat-field with a polarised blank"
    Dividing raw images by a blank taken through the polariser (and quarter-wave
    plate) forces every analyser angle to read the same, so the blank's Stokes
    state becomes `S1 = S2 = 0`. That erases the real source polarisation the model
    assumes. With linear illumination, the 90° pixels read close to zero and the
    division breaks down. With circular illumination, a quarter-wave plate is only
    exactly quarter-wave at one wavelength, so the other colours are elliptical.
    Flat-fielding with the blank removes that ellipticity and biases the
    retardance. This is the reason the old `blank_frame_file` and `blank_roi`
    flat field was split up.

## What to capture

All references must match the experiment's exposure settings, crop and
binning. You can give a list of files for any reference and they are averaged,
which is worthwhile for reducing noise.

1. **Dark**: lens capped or source off. Several frames.
2. **Flat**: remove the source polariser *and* quarter-wave plate, so unpolarised
   light passes through the bath and reaches the camera. Several frames. Point
   it at a uniform region (`flat_roi`). Stress birefringence in the tank walls
   doesn't matter for unpolarised light. Avoid oblique reflections, which partially
   polarise light. The code warns if the gains differ by more than 25%.
3. **Linear blank** (optional, recommended): polariser in, quarter-wave plate
   out, no stressed material in the beam. The measured degree of linear
   polarisation per colour is `D`. The report also gives the polariser
   angle it sees (`linear_blank_aolp_deg`).
4. **Source blank**: the complete optics exactly as used for the experiment,
   with no stressed material in the beam: the bath with fluid but no particles, or a
   particle-free region of the experiment image itself (`blank_roi`). The
   camera measures S1 and S2. The source is assumed fully polarised, so
   `|S3| = sqrt(1 - S1² - S2²)`, with handedness taken from the sign of S3 in
   your nominal `S_i_hat`. For a nominal linear source, S3 is set to 0 and the
   linear part is scaled to unit length.

### With immersed, index-matched particles

The bath walls, windows, fluid and any fixtures sit in the beam for every
image. Measure the source blank through all of them. Take it with the bath filled
and the particles out, or from a particle-free region of each image. That way
whatever they do to the polarisation is folded into the measured `S_i_hat`.
Take blanks at a couple of positions across the field. If `spatial_std_S1_S2`
in the diagnostics is large compared with your signal, the source state varies
across the field (wall stress, quarter-wave-plate non-uniformity, angle of
incidence). Use a blank ROI close to the region you analyse.

Linear and circular illumination use the same references. Only the source
blank and the nominal `S_i_hat` differ.

## image-to-stress keys

```json5
{
  S_i_hat: [0, 0, 1],               // nominal; sets handedness when measuring
  dark_field: ["dark_0.tiff", "dark_1.tiff"],
  flat_field: "flat_unpolarised.tiff",
  flat_roi: [100, 400, 100, 400],    // optional
  linear_blank: "blank_linear.tiff", // optional
  blank_roi: [430, 530, 680, 810],   // particle-free region
  source_blank: "blank_bath.tiff",   // optional; default is the input image itself
}
```

The detector correction starts from `optics_file` (or else `calibration_file`).
Each direct reference replaces only its own part: `dark_field` the offset,
`flat_field` the gains, `linear_blank` the analyser efficiency. ROIs are
`[x1, x2, y1, y2]` in the loaded image, before `crop` and `binning`.

## Optics profile

`characterise-optics optics.json5` takes the calibration-style keys below
(plus nominal `S_i_hat` and `output_profile`). It writes an optics profile
(detector correction, plus measured `S_i_hat` if a source blank is given) and a
report with checks. Use it as `optics_file` in both `image-to-stress` and
calibration configs.

## Calibration keys

`optics_file`, or `dark_frame_file`, `flat_frame_file` (+ `flat_roi`), `linear_blank_frame_file`
(+ `linear_blank_roi`), and `source_blank_frame_file` (+ `source_blank_roi`).
The no-load calibration image works well as the source blank, using an ROI
outside the disk. The measured per-colour `S_i_hat` and the detector correction
are written to the profile and used automatically by `image-to-stress`.

## Inversion with a measured source

The closed-form inversions in seeding assume an exactly linear or exactly
circular source shared by all colours. When `S_i_hat` is per-colour or
elliptical, seeding uses a general inversion. It finds the retarder axis from the
change in the linear Stokes components, then picks the per-colour retardances
that agree on one principal-stress difference.

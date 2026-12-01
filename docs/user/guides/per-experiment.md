# Guide: running an experiment

Use this for each experiment session once the setup has been characterised
([new setup guide](new-setup.md)) and the particle material calibrated.

You need:

- `optics/optics_profile.json` from `characterise-optics`
- the material's calibration profile (for `C`), or `C` values entered directly
- the camera settings you recorded during setup

## Before you start

- [ ] Nothing in the setup has changed: same camera, lens, source, polariser,
      QWP orientation and tank. If something has, redo the [setup](new-setup.md).
- [ ] The camera is in manual mode with the recorded settings (or a new exposure; see the next step).
- [ ] No image is saturated in any channel at the experiment's peak load.

## 1. Take a dark (every session)

Take 10–20 frames with the lens capped, **at the exposure and gain used for this
experiment**. The black level drifts with temperature and changes with
exposure. Reusing the setup's gains and analyser efficiency is fine: they are
relative quantities and don't depend on exposure.

## 2. Measure the source state (every session)

The polarisation reaching the camera depends on the fluid, the tank walls (and
any stress from clamping them), and fixtures in the beam. Measure it on the day.
Choose one approach:

- **A. Particle-free region in every image (preferred).** If some part of the
  field has only fluid in it in every frame, set `blank_roi` to that region. The
  source is then re-measured for every image, which also absorbs slow drift.
- **B. Bath blank before adding particles.** Fill the tank, set up the
  fixtures, and take 10–20 frames before any particles go in. Pass them as
  `source_blank` and set `blank_roi` to the region you will analyse.

If you do neither, the source state stored in the optics profile is used.

## 3. Configure `image-to-stress`

```json5
{
  input_filename: "run_042/frame_0100.tiff",
  optics_file: "optics/optics_profile.json",
  calibration_file: "calib/material_profile.json",  // C and wavelengths
  thickness: 0.01,

  dark_field: ["run_042/dark_000.tiff", "run_042/dark_001.tiff"],  // replaces only the offset
  blank_roi: [430, 530, 680, 810],                  // particle-free region, before crop/binning
  // source_blank: ["run_042/bath_000.tiff"],       // approach B only

  crop: [900, 1540, 361, 1001],
  output_filename: "run_042/stress_0100.tiff",
}
```

```bash
image-to-stress run_042.json5
```

How the corrections combine:

- **Detector correction.** It starts from the optics profile. A direct
  `dark_field` replaces only the dark offset, `flat_field` only the gains, and
  `linear_blank` only `D`.
- **Source state.** Measured in `blank_roi` when that is set. Otherwise it is
  `S_i_hat` from the config, then the optics profile, then the calibration
  profile. Handedness comes from whichever nominal `S_i_hat` applies, so you
  don't need to set `S_i_hat` when using an optics profile.

## 4. Sanity checks

- **Measured source.** `image-to-stress` prints the source state it measured
  for each colour. Compare it with `S_i_hat` in the optics profile. A change of
  more than about 0.02 in S1 or S2 means something in the light path has
  changed: tank clamping, temperature, or a knocked QWP. That isn't necessarily
  wrong, since the measured value is used, but find out why.
- **Unloaded image.** Process a frame with the particles in place but no load
  applied. The recovered stress should be close to zero apart from residual
  stress in the particles. A uniform offset across the whole field usually means
  the source state is wrong for that region; use a closer `blank_roi`.
- **Wavelength consistency.** With all three colours, a wrong source state
  shows up as disagreement between channels (noisy fringe orders in the seed).
  Set `debug: true` to inspect it.

## 5. Record

Keep each run's config, dark frames and source blanks with the results. Record
which optics profile and calibration profile you used (the configs do this
if you keep them).

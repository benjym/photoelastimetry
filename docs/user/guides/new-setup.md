# Guide: setting up a new camera or light source

Do this once whenever the optical setup changes. The result is an **optics
profile**: the camera's per-angle gains and analyser efficiency, plus the
polarisation state your light source actually delivers in each colour. Every
experiment then reuses it.

Then calibrate the stress-optic coefficient `C` of each particle material once,
using the optics profile.

| Frequency | Inputs | Command | Output |
|---|---|---|---|
| Once per optical setup | dark, flat, linear blank, source blank | `characterise-optics` | optics profile |
| Once per particle material | optics profile + loaded-disk images | `calibrate-photoelastimetry` | calibration profile (`C`) |
| Every experiment | both profiles + a fresh dark + source blank | `image-to-stress` | stress maps |

## When to redo this

Redo it when any of these changes:

- camera, lens, or camera colour/pixel settings (bit depth, binning mode, white balance)
- light source, diffuser, or colour filters
- source polariser or quarter-wave plate (QWP): replaced, rotated, or re-mounted
- the tank or bath (walls and windows are part of the light path)

A change in exposure time or gain does **not** need a new setup. Take a fresh
dark at the new exposure instead (see the [per-experiment guide](per-experiment.md)).

## 0. Fix the camera settings

- Turn off everything automatic: auto-exposure, auto-gain, auto white balance,
  gamma, and any in-camera "enhancement".
- Choose one exposure and gain and use it for **all** the reference images below.
  The flat (step 2) has no polariser in the beam, so it is the brightest image.
  Set the exposure so the flat's brightest channel stays below about 90% of full
  scale. If the experiment needs a longer exposure, dim the source or add a
  neutral-density filter for the flat; don't change the exposure.
- Write the settings down. You'll need the same ones for each experiment's dark frame.

## 1. Align the source optics (circular light)

- The QWP fast axis should be at 45° to the polariser.
- A single-wavelength QWP is only exactly quarter-wave at its design wavelength.
  The other colours come out elliptical. That is expected and is measured in
  step 4, so it is not an error.
- To fine-tune alignment, run `characterise-optics` with only the dark and a source
  blank (steps 1 and 4 below) while you rotate the QWP. Minimise the
  "residual linear part" reported for the channel nearest the QWP's design
  wavelength (usually green).

## 2. Capture the reference images

Take at least 10–20 frames of each and pass them as a list; they are averaged.
Use the same exposure for all of them (step 0). Fill the tank with fluid for every
reference image, but put **no particles** in the beam.

| # | Name | Source optics | What it measures |
|---|---|---|---|
| 1 | **Dark** | light off or lens capped | black level |
| 2 | **Flat** | polariser **out**, QWP **out** | relative gain of the 0/45/90/135° pixels |
| 3 | **Linear blank** | polariser **in**, QWP **out** | analyser efficiency `D` per colour, and the polariser angle the camera sees |
| 4 | **Source blank** | polariser **in**, QWP **in** (exactly as for experiments) | the incoming state `S_i_hat` per colour |

Notes:

- **Flat.** The light must reach the camera unpolarised. The bath is fine: stress in
  the walls can't polarise unpolarised light. Avoid strongly oblique views through
  windows and stray reflections, which partially polarise light. If the
  illumination isn't uniform, set `flat_roi` to a uniform area.
- **Linear-light experiments.** The linear blank and the source blank are the same
  image. Pass it as both.
- **Source blank.** Take it in a few positions, or use a large ROI, to see whether
  the state varies across the field (stress in the tank walls, QWP
  non-uniformity, angle of incidence). The report gives the spatial spread.

## 3. Run `characterise-optics`

```json5
// optics.json5
{
  S_i_hat: [0, 0, 1],    // nominal: sign of S3 = handedness (use [1, 0, 0] for linear light)
  dark_frame_file: ["ref/dark_000.tiff", "ref/dark_001.tiff" /* ... */],
  flat_frame_file: ["ref/flat_000.tiff" /* ... */],
  flat_roi: [200, 1800, 200, 1400],          // optional, [x1, x2, y1, y2]
  linear_blank_frame_file: ["ref/linear_000.tiff" /* ... */],
  source_blank_frame_file: ["ref/source_000.tiff" /* ... */],
  source_blank_roi: [800, 1200, 600, 900],   // the region you will analyse
  output_profile: "optics/optics_profile.json",
  provenance: {camera: "...", exposure_us: 20000, gain_db: 0, notes: "achromatic QWP, LED panel"},
}
```

```bash
characterise-optics optics.json5
```

This writes `optics/optics_profile.json` and `optics/optics_profile_report.md`,
and prints the checks.

## 4. Read the checks

| Check | Healthy | If it warns |
|---|---|---|
| Per-angle gain spread | a few % | Above 10%: the flat probably wasn't unpolarised. Make sure polariser and QWP are both out and look for reflections. |
| Analyser efficiency `D` | typically 0.9–1 (lower in blue) | Below 0.9: the polariser may be poor or not fully in, or the QWP wasn't removed for the linear blank. |
| Polariser angle seen by camera | matches how you mounted it | A few degrees off is fine; this is only informational. |
| Circular source: residual linear part | near 0 at the QWP design wavelength, larger in the other colours | Large in every colour: check the QWP is at 45°. Otherwise it's only a note: the measured state is used. |
| Linear source DoLP | > 0.95 | Something depolarises or adds ellipticity: fluid, walls, stray light. |
| Spatial std of S1, S2 | < 0.02 | The source varies across the field. Use a blank ROI near your analysis region in every experiment. |

## 5. Calibrate the material

Follow the [calibration workflow](../workflows/calibration.md), using the optics
profile instead of raw reference frames:

```json5
{
  method: "brazilian_disk",
  optics_file: "optics/optics_profile.json",   // detector correction + measured S_i_hat
  wavelengths: [650, 550, 450],
  thickness: 0.01,
  geometry: { /* ... */ },
  load_steps: [ /* ... */ ],
  // fit.S_i_hat is optional when optics_file has a measured S_i_hat
}
```

!!! tip "Handedness check"
    If the calibration fit is poor (structured residuals with the sign of the
    linear Stokes components reversed), the nominal handedness is probably wrong.
    Flip the sign of S3 in the optics config's `S_i_hat`, re-run
    `characterise-optics`, then re-run the calibration.

## 6. Archive

Keep together:

- the reference images
- `optics.json5`
- the optics profile and report
- the calibration profile
- the camera settings you wrote down in step 0

Every analysis should point at a specific optics profile, so put a date or
version in its file name.

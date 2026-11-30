"""
Detector and source reference corrections.

Raw polarisation-camera intensities mix three separate things, each corrected from
its own reference image:

1. **Dark offset** (``dark``): camera black level, subtracted from every raw image.
2. **Per-angle gain** (``flat``): relative response of the 0/45/90/135 degree pixels.
   Measured under *unpolarised* light reaching the camera (e.g. source polariser and
   quarter-wave plate removed), so every analyser angle should see the same intensity.
3. **Analyser efficiency** (``linear_blank``, optional): the on-chip polarisers have a
   finite extinction ratio, which shrinks every measured linear Stokes component by a
   factor ``D`` per colour. Measured with the source polariser in but the quarter-wave
   plate out, i.e. light that is fully linearly polarised, so ``|S_lin_hat| = D``.

These three are *detector* properties, applied in raw intensity space by
:func:`apply_detector_correction`. The polarisation state of the light leaving the
source optics is a separate quantity: it is measured from a fully polarised blank
(full optics, no stressed material) by :func:`measure_source_stokes` and used as
``S_i_hat`` in the forward model and inversion. It must *not* be divided out of the
images as a flat field, because that would erase the incoming polarisation.

All references are stacks of shape ``[H, W, C, 4]`` (analyser order 0, 45, 90, 135
degrees), reduced to per-channel scalars by medians over an optional ROI
``[x1, x2, y1, y2]``. Several frames of the same reference may be supplied and are
averaged.
"""

import warnings

import numpy as np

import photoelastimetry.io

DETECTOR_MODE = "dark_flat"
LEGACY_BLANK_MODE = "dark_blank_scalar"


def load_reference(paths, loader=None, expected_shape=None):
    """
    Load one reference path or a list of paths, averaging multiple frames.

    Parameters
    ----------
    paths : str or list of str
        Image path(s) of the same reference.
    loader : callable, optional
        ``loader(path) -> ndarray``; defaults to :func:`photoelastimetry.io.load_image`.
    expected_shape : tuple, optional
        Required shape of every frame.

    Returns
    -------
    ndarray
        Mean of the frames as float, shape ``[H, W, C, 4]``.
    """
    if loader is None:

        def loader(path):
            return photoelastimetry.io.load_image(path)[0]

    if isinstance(paths, (str, bytes)) or hasattr(paths, "__fspath__"):
        paths = [paths]
    paths = list(paths)
    if len(paths) == 0:
        raise ValueError("Reference image list is empty.")

    total = None
    for path in paths:
        frame = np.asarray(loader(path), dtype=float)
        if frame.ndim != 4 or frame.shape[-1] != 4:
            raise ValueError(f"Reference images must have shape [H, W, C, 4]; got {frame.shape} for {path}.")
        if expected_shape is not None and frame.shape != tuple(expected_shape):
            raise ValueError(f"Reference {path} has shape {frame.shape}; expected {tuple(expected_shape)}.")
        if total is not None and frame.shape != total.shape:
            raise ValueError(f"Reference frames must share one shape; got {frame.shape} and {total.shape}.")
        total = frame if total is None else total + frame
    return total / len(paths)


def _roi_view(image, roi):
    """Return the ROI ``[x1, x2, y1, y2]`` of an image (the whole image when None)."""
    if roi is None:
        return image
    x1, x2, y1, y2 = [int(v) for v in roi]
    H, W = image.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > W or y2 > H or x1 >= x2 or y1 >= y2:
        raise ValueError(
            f"ROI must be [x1, x2, y1, y2] within image bounds; got {list(roi)} for {image.shape}."
        )
    return image[y1:y2, x1:x2]


def _stokes_hat(image):
    """Normalised linear Stokes components, shape ``[..., C, 2]``, and S0."""
    i0, i45, i90, i135 = (image[..., k] for k in range(4))
    S0 = i0 + i90
    safe = np.where(np.abs(S0) > 0, S0, np.nan)
    return np.stack([(i0 - i90) / safe, (i45 - i135) / safe], axis=-1), S0


def identity_detector_correction(n_channels):
    """Correction that leaves images unchanged."""
    return {
        "mode": DETECTOR_MODE,
        "offset": np.zeros((n_channels, 4)).tolist(),
        "gain": np.ones((n_channels, 4)).tolist(),
        "analyser_efficiency": np.ones(n_channels).tolist(),
    }


def compute_detector_correction(
    n_channels=None, dark=None, flat=None, linear_blank=None, flat_roi=None, linear_blank_roi=None, base=None
):
    """
    Build the detector correction from whichever reference stacks are available.

    Parameters
    ----------
    n_channels : int, optional
        Number of colour channels; inferred from the first reference given.
    dark : ndarray, optional
        Dark stack (lens capped / source off). Median per channel/angle is the offset.
    flat : ndarray, optional
        Unpolarised-illumination stack. Gives relative per-angle gains (mean 1 per channel),
        so corrected images stay in dark-subtracted counts.
    linear_blank : ndarray, optional
        Fully linearly polarised stack (polariser in, quarter-wave plate out, no sample).
        Gives the analyser efficiency ``D`` per channel.
    flat_roi, linear_blank_roi : list, optional
        ``[x1, x2, y1, y2]`` regions used for the medians.
    base : dict, optional
        Existing correction (e.g. from an optics profile). Parts without a new reference are
        kept from it, so a fresh dark replaces only the offset while the stored per-angle gains
        and analyser efficiency (relative quantities) still apply.

    Returns
    -------
    dict
        ``{"mode", "offset" [C,4], "gain" [C,4], "analyser_efficiency" [C], "diagnostics"}``.
    """
    refs = [r for r in (dark, flat, linear_blank) if r is not None]
    if n_channels is None:
        if not refs:
            raise ValueError("n_channels is required when no reference images are given.")
        n_channels = np.asarray(refs[0]).shape[2]
    for ref in refs:
        ref = np.asarray(ref)
        if ref.ndim != 4 or ref.shape[2:] != (n_channels, 4):
            raise ValueError(f"Reference stacks must have shape [H, W, {n_channels}, 4]; got {ref.shape}.")

    correction = identity_detector_correction(n_channels)
    if base is not None:
        for key in ("offset", "gain", "analyser_efficiency"):
            if key in base:
                correction[key] = base[key]
        if np.asarray(correction["gain"]).shape != (n_channels, 4):
            raise ValueError(f"Base detector correction does not have {n_channels} colour channels.")
    diagnostics = {}

    offset = np.asarray(correction["offset"], dtype=float)
    if dark is not None:
        offset = np.median(np.asarray(dark, dtype=float), axis=(0, 1))
    correction["offset"] = offset.tolist()

    gain = np.asarray(correction["gain"], dtype=float)
    if flat is not None:
        response = np.median(_roi_view(np.asarray(flat, dtype=float), flat_roi), axis=(0, 1)) - offset
        if np.any(response <= 0):
            raise ValueError("Flat-field response minus dark offset is non-positive for some channel/angle.")
        gain = response / response.mean(axis=1, keepdims=True)
        if np.any(np.abs(gain - 1) > 0.25):
            warnings.warn(
                "Per-angle gains from the flat differ by more than 25%. Check the flat is unpolarised "
                f"at the camera (gains: {np.round(gain, 3).tolist()}).",
                stacklevel=2,
            )
        diagnostics["gain_spread"] = (gain.max(axis=1) - gain.min(axis=1)).tolist()
    correction["gain"] = gain.tolist()

    efficiency = np.asarray(correction["analyser_efficiency"], dtype=float)
    if linear_blank is not None:
        partial = dict(correction, analyser_efficiency=np.ones(n_channels).tolist())
        corrected = apply_detector_correction(
            _roi_view(np.asarray(linear_blank, dtype=float), linear_blank_roi), partial
        )
        s_hat, _ = _stokes_hat(corrected)
        dolp = np.linalg.norm(s_hat, axis=-1)
        efficiency = np.nanmedian(dolp.reshape(-1, n_channels), axis=0)
        if np.any(efficiency < 0.5):
            raise ValueError(
                f"Linear blank degree of polarisation is implausibly low ({efficiency.tolist()}); "
                "it should be fully linearly polarised light (polariser in, quarter-wave plate out)."
            )
        if np.any(efficiency > 1.02):
            warnings.warn(
                f"Linear blank DoLP exceeds 1 ({efficiency.tolist()}); check dark/flat. Clipping to 1.",
                stacklevel=2,
            )
        efficiency = np.minimum(efficiency, 1.0)
        aolp = 0.5 * np.arctan2(
            np.nanmedian(s_hat[..., 1].reshape(-1, n_channels), axis=0),
            np.nanmedian(s_hat[..., 0].reshape(-1, n_channels), axis=0),
        )
        diagnostics["linear_blank_aolp_deg"] = np.degrees(aolp).tolist()
    correction["analyser_efficiency"] = efficiency.tolist()

    correction["diagnostics"] = diagnostics
    return correction


def apply_detector_correction(data, correction):
    """
    Apply a detector correction to an image stack ``[H, W, C, 4]``.

    Subtracts the dark offset, divides by the per-angle gain, then rescales each
    orthogonal analyser pair about its mean by ``1 / D`` to undo finite analyser
    extinction (this leaves S0 unchanged and divides S1, S2 by ``D``).

    Legacy ``blank_correction`` dictionaries (``offset`` + ``scale``) are also accepted.
    """
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 4 or arr.shape[-1] != 4:
        raise ValueError(f"Image data must have shape [H, W, C, 4], got {arr.shape}.")
    if correction is None:
        return arr

    offset = np.asarray(correction.get("offset", np.zeros((arr.shape[2], 4))), dtype=float)
    if "gain" in correction:
        inv_gain = 1.0 / np.asarray(correction["gain"], dtype=float)
    elif "scale" in correction:
        inv_gain = np.asarray(correction["scale"], dtype=float)
    else:
        raise ValueError("Detector correction must contain 'gain' (or legacy 'scale').")

    for name, value in (("offset", offset), ("gain", inv_gain)):
        if value.shape != (arr.shape[2], 4):
            raise ValueError(
                f"Detector correction {name} must have shape ({arr.shape[2]}, 4) to match the data; "
                f"got {value.shape}."
            )

    out = (arr - offset) * inv_gain

    efficiency = correction.get("analyser_efficiency")
    if efficiency is not None:
        D = np.asarray(efficiency, dtype=float).reshape(-1)
        if D.shape != (arr.shape[2],):
            raise ValueError(f"analyser_efficiency must have length {arr.shape[2]}; got {D.shape}.")
        if np.any(D <= 0):
            raise ValueError("analyser_efficiency must be positive.")
        if not np.allclose(D, 1.0):
            for a, b in ((0, 2), (1, 3)):
                mean = 0.5 * (out[..., a] + out[..., b])
                half = 0.5 * (out[..., a] - out[..., b]) / D
                out[..., a] = mean + half
                out[..., b] = mean - half
    return out


def measure_source_stokes(source_blank, correction=None, nominal_S_i_hat=None, roi=None):
    """
    Measure the incoming polarisation state per colour from a fully polarised blank.

    The blank is a frame through the complete source optics (polariser and, for
    circular illumination, quarter-wave plate) with no stressed material, for example
    the bath with no particles, or a particle-free ROI in an experiment image.

    The camera measures only S1 and S2. The source is assumed fully polarised, so
    ``|S3| = sqrt(1 - S1^2 - S2^2)``, with its sign (handedness) taken from
    ``nominal_S_i_hat``. If the nominal state is linear (``S3 = 0``), the measured
    linear components are renormalised to unit length and ``S3 = 0``.

    Parameters
    ----------
    source_blank : ndarray
        Blank stack ``[H, W, C, 4]`` (raw; the detector correction is applied here).
    correction : dict, optional
        Detector correction from :func:`compute_detector_correction`.
    nominal_S_i_hat : array-like
        Nominal source, e.g. ``[0, 0, 1]`` or ``[1, 0, 0]``; one state or one per channel.
    roi : list, optional
        ``[x1, x2, y1, y2]`` region of the blank to use.

    Returns
    -------
    S_i_hat : ndarray, shape (C, 3)
        Measured incoming state per channel.
    diagnostics : dict
        Median S1/S2, their spatial standard deviation, measured DoLP and the
        ellipticity angle of the returned state per channel.
    """
    from photoelastimetry.seeding import source_stokes_per_channel

    blank = np.asarray(source_blank, dtype=float)
    if blank.ndim != 4 or blank.shape[-1] != 4:
        raise ValueError(f"Source blank must have shape [H, W, C, 4], got {blank.shape}.")
    n_channels = blank.shape[2]
    if nominal_S_i_hat is None:
        raise ValueError("nominal_S_i_hat is required to fix the handedness of the measured source.")
    nominal = source_stokes_per_channel(nominal_S_i_hat, n_channels)

    corrected = apply_detector_correction(_roi_view(blank, roi), correction)
    s_hat, _ = _stokes_hat(corrected)
    s_flat = s_hat.reshape(-1, n_channels, 2)
    s_med = np.nanmedian(s_flat, axis=0)
    s_std = np.nanstd(s_flat, axis=0)
    dolp = np.linalg.norm(s_med, axis=-1)

    S = np.zeros((n_channels, 3))
    for c in range(n_channels):
        if abs(nominal[c, 2]) < 1e-12:
            norm = dolp[c] if dolp[c] > 1e-12 else 1.0
            S[c, :2] = s_med[c] / norm
        else:
            lin = s_med[c] / max(dolp[c], 1.0)
            S[c, :2] = lin
            S[c, 2] = np.sign(nominal[c, 2]) * np.sqrt(max(0.0, 1.0 - float(lin @ lin)))

    if np.any(dolp > 1.05):
        warnings.warn(
            f"Source blank DoLP exceeds 1 ({np.round(dolp, 3).tolist()}); check the detector correction.",
            stacklevel=2,
        )

    diagnostics = {
        "median_S1_S2": s_med.tolist(),
        "spatial_std_S1_S2": s_std.tolist(),
        "measured_dolp": dolp.tolist(),
        "ellipticity_deg": np.degrees(0.5 * np.arcsin(np.clip(S[:, 2], -1, 1))).tolist(),
    }
    return S, diagnostics

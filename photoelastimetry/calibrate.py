"""
Calibration workflows for photoelastimetry experiments.

This module fits per-wavelength stress-optic coefficients (C) for an explicit
incoming polarisation state (S_i_hat) from a multi-load calibration sequence.

Detector corrections (dark offset, per-angle gain from an unpolarised flat, and
analyser efficiency from a linear blank) are applied to raw intensities. The
incoming polarisation state is either the nominal ``fit.S_i_hat`` or, when a
polarised source blank is given, measured per colour from that blank. See
:mod:`photoelastimetry.reference`.

Supported calibration methods:
- ``brazilian_disk``: diametrically-loaded disk with analytical stress field.
- ``coupon_test``: uniaxial coupon with nominal stress in a gauge ROI.
"""

import json
import os
import warnings
from copy import deepcopy
from datetime import datetime, timezone

import json5
import numpy as np
from scipy.optimize import least_squares

import photoelastimetry.io
from photoelastimetry.generate.disk import diametrical_stress_cartesian
from photoelastimetry.image import (
    compute_normalised_stokes,
    compute_stokes_components,
    predict_stokes,
    simulate_four_step_polarimetry,
)
from photoelastimetry.reference import (
    apply_detector_correction,
    compute_detector_correction,
    load_reference,
    measure_source_stokes,
)
from photoelastimetry.seeding import (
    _general_retardance_candidates,
    _is_ideal_shared_source,
    invert_wrapped_retardance,
    source_stokes_per_channel,
)

# Backwards-compatible name: applies both the new detector correction and legacy blank corrections.
apply_blank_correction = apply_detector_correction


def _normalise_wavelengths(wavelengths):
    """Return wavelengths as a 1D float array in meters."""
    wl = np.asarray(wavelengths, dtype=float)
    if wl.ndim == 0:
        wl = wl.reshape(1)
    if np.max(wl) > 1e-6:
        wl = wl * 1e-9
    return wl


def _safe_relative_path(path, base_dir):
    """Convert path to relative form when possible."""
    if path is None:
        return None
    try:
        return os.path.relpath(path, start=base_dir)
    except ValueError:
        return path


def _relative_reference_paths(paths, base_dir):
    """Relative form of one reference path or a list of them."""
    if paths is None or isinstance(paths, (str, bytes)):
        return _safe_relative_path(paths, base_dir)
    return [_safe_relative_path(p, base_dir) for p in paths]


def _as_float_array(value, expected_length=None, name="value"):
    """Coerce input to 1D float numpy array and optionally validate length."""
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if expected_length is not None:
        if arr.size == 1 and expected_length > 1:
            arr = np.full(expected_length, float(arr.item()), dtype=float)
        elif arr.size != expected_length:
            raise ValueError(f"{name} must have length {expected_length}, got {arr.size}.")
    return arr.astype(float)


def load_calibration_profile(profile_file):
    """
    Load and validate a calibration profile.

    Parameters
    ----------
    profile_file : str
        Path to calibration JSON/JSON5 profile.

    Returns
    -------
    dict
        Validated calibration profile.
    """
    if not os.path.exists(profile_file):
        raise ValueError(f"Calibration file not found: {profile_file}")

    with open(profile_file, "r") as f:
        profile = json5.load(f)

    required = {
        "version",
        "method",
        "wavelengths",
        "C",
        "S_i_hat",
        "fit_metrics",
        "provenance",
    }
    missing = sorted(required.difference(profile.keys()))
    if missing:
        raise ValueError(f"Calibration profile missing required keys: {missing}")

    supported_methods = {"brazilian_disk", "coupon_test"}
    if profile["method"] not in supported_methods:
        raise ValueError(
            f"Unsupported calibration method '{profile['method']}'. "
            f"Supported methods: {sorted(supported_methods)}."
        )

    wavelengths = _normalise_wavelengths(profile["wavelengths"])
    C = _as_float_array(profile["C"], expected_length=wavelengths.size, name="C")

    S_i_hat = np.asarray(profile["S_i_hat"], dtype=float)
    if S_i_hat.ndim == 1:
        if S_i_hat.size == 2:
            S_i_hat = np.append(S_i_hat, 0.0)
        if S_i_hat.size != 3:
            raise ValueError(f"S_i_hat must have length 2 or 3, got {S_i_hat.size}.")
    elif S_i_hat.shape != (wavelengths.size, 3):
        raise ValueError(f"Per-channel S_i_hat must have shape ({wavelengths.size}, 3), got {S_i_hat.shape}.")

    if "detector_correction" in profile:
        correction = profile["detector_correction"]
        keys = ("offset", "gain")
    elif "blank_correction" in profile:
        correction = profile["blank_correction"]
        keys = ("offset", "scale")
        if correction.get("mode") == "dark_blank_scalar":
            warnings.warn(
                "Calibration profile uses the legacy polarised-blank flat field, which divides out the "
                "incoming polarisation. Re-run calibration with flat_frame_file / source_blank_frame_file.",
                stacklevel=2,
            )
    else:
        raise ValueError("Calibration profile missing required key 'detector_correction'.")

    for key in keys:
        if key not in correction:
            raise ValueError(f"Detector correction must contain '{key}'.")
        arr = np.asarray(correction[key], dtype=float)
        if arr.shape != (wavelengths.size, 4):
            raise ValueError(
                f"Detector correction {key} must have shape ({wavelengths.size}, 4); got {arr.shape}."
            )

    validated = dict(profile)
    validated["wavelengths"] = wavelengths.tolist()
    validated["C"] = C.tolist()
    validated["S_i_hat"] = S_i_hat.tolist()
    validated["detector_correction"] = correction
    return validated


def validate_calibration_config(config):
    """
    Validate and normalise calibration configuration.

    Parameters
    ----------
    config : dict
        Calibration configuration loaded from JSON5.

    Returns
    -------
    dict
        Normalised configuration with defaults.
    """
    method = config.get("method", "brazilian_disk")
    supported_methods = {"brazilian_disk", "coupon_test"}
    if method not in supported_methods:
        raise ValueError(f"Unsupported method='{method}'. Supported methods are {sorted(supported_methods)}.")

    if "wavelengths" not in config:
        raise ValueError("Calibration config must include 'wavelengths'.")
    wavelengths = _normalise_wavelengths(config["wavelengths"])

    if "thickness" not in config:
        raise ValueError("Calibration config must include 'thickness'.")
    thickness = float(config["thickness"])
    if thickness <= 0:
        raise ValueError("thickness must be positive.")

    geometry = dict(config.get("geometry", {}))
    if method == "brazilian_disk":
        for key in ("radius_mm", "radius_px", "center_px"):
            if key not in geometry:
                raise ValueError(f"geometry must include '{key}' for method='brazilian_disk'.")

        radius_mm = float(geometry["radius_mm"])
        radius_px = float(geometry["radius_px"])
        center_px = np.asarray(geometry["center_px"], dtype=float)
        radius_m = radius_mm * 1e-3

        if radius_mm <= 0:
            raise ValueError("geometry.radius_mm must be positive.")
        if radius_px <= 0:
            raise ValueError("geometry.radius_px must be positive.")
        if radius_m <= 0:
            raise ValueError("geometry.radius_mm must be positive.")

        pixels_per_meter = radius_px / radius_m
        if pixels_per_meter <= 0:
            raise ValueError("Derived pixels_per_meter must be positive from geometry.radius_mm/radius_px.")
        if center_px.size != 2:
            raise ValueError("geometry.center_px must have two elements [cx, cy].")

        edge_margin_fraction = float(geometry.get("edge_margin_fraction", 0.9))
        contact_exclusion_fraction = float(geometry.get("contact_exclusion_fraction", 0.12))
        if not (0 < edge_margin_fraction <= 1):
            raise ValueError("geometry.edge_margin_fraction must be in (0, 1].")
        if not (0 <= contact_exclusion_fraction < 1):
            raise ValueError("geometry.contact_exclusion_fraction must be in [0, 1).")

        geometry_validated = {
            "radius_mm": radius_mm,
            "radius_px": radius_px,
            "radius_m": radius_m,
            "center_px": center_px,
            "pixels_per_meter": pixels_per_meter,
            "edge_margin_fraction": edge_margin_fraction,
            "contact_exclusion_fraction": contact_exclusion_fraction,
        }
    else:
        for key in ("gauge_roi_px", "coupon_width_m"):
            if key not in geometry:
                raise ValueError(f"geometry must include '{key}' for method='coupon_test'.")

        gauge_roi_px = np.asarray(geometry["gauge_roi_px"], dtype=int)
        if gauge_roi_px.size != 4:
            raise ValueError("geometry.gauge_roi_px must be [x0, x1, y0, y1].")
        x0, x1, y0, y1 = [int(v) for v in gauge_roi_px]
        if x0 >= x1 or y0 >= y1:
            raise ValueError("geometry.gauge_roi_px must satisfy x0<x1 and y0<y1.")

        coupon_width_m = float(geometry["coupon_width_m"])
        if coupon_width_m <= 0:
            raise ValueError("geometry.coupon_width_m must be positive.")

        load_axis = str(geometry.get("load_axis", "x")).lower()
        if load_axis not in {"x", "y"}:
            raise ValueError("geometry.load_axis must be 'x' or 'y'.")

        transverse_stress_ratio = float(geometry.get("transverse_stress_ratio", 0.0))
        if not (-1.0 <= transverse_stress_ratio <= 1.0):
            raise ValueError("geometry.transverse_stress_ratio must be in [-1, 1].")

        roi_margin_px = int(geometry.get("roi_margin_px", 0))
        if roi_margin_px < 0:
            raise ValueError("geometry.roi_margin_px must be >= 0.")

        geometry_validated = {
            "gauge_roi_px": np.array([x0, x1, y0, y1], dtype=int),
            "coupon_width_m": coupon_width_m,
            "load_axis": load_axis,
            "transverse_stress_ratio": transverse_stress_ratio,
            "roi_margin_px": roi_margin_px,
        }

    load_steps = list(config.get("load_steps", []))
    if len(load_steps) == 0:
        raise ValueError("Calibration requires at least one load_step.")

    normalised_steps = []
    for step in load_steps:
        if "image_file" not in step or "load" not in step:
            raise ValueError("Each load step must include 'image_file' and 'load'.")
        image_file = step["image_file"]
        if not os.path.exists(image_file):
            raise ValueError(f"Calibration load-step image not found: {image_file}")
        normalised_steps.append({"image_file": image_file, "load": float(step["load"])})

    load_zero_tolerance = float(config.get("load_zero_tolerance", 1e-9))
    n_no_load = sum(abs(step["load"]) <= load_zero_tolerance for step in normalised_steps)
    n_loaded = sum(abs(step["load"]) > load_zero_tolerance for step in normalised_steps)
    if len(normalised_steps) < 4:
        warnings.warn(
            "Calibration usually benefits from at least 4 load_steps including a no-load image; "
            "continuing with the available data may reduce robustness.",
            stacklevel=2,
        )
    if n_no_load < 1:
        warnings.warn(
            "Calibration usually benefits from at least one no-load step (load ≈ 0); "
            "continuing without it may reduce robustness.",
            stacklevel=2,
        )
    if n_loaded < 3:
        warnings.warn(
            "Calibration usually benefits from at least three non-zero load steps; "
            "continuing with fewer loaded states may reduce identifiability and fit stability.",
            stacklevel=2,
        )

    fit_cfg = dict(config.get("fit", {}))
    if "initial_S_i_hat" in fit_cfg:
        raise ValueError("fit.initial_S_i_hat is no longer supported; use fit.S_i_hat.")
    optics_profile = None
    if config.get("optics_file") is not None:
        optics_profile = load_optics_profile(config["optics_file"])
    if "S_i_hat" not in fit_cfg:
        optics_source = None if optics_profile is None else optics_profile.get("S_i_hat")
        if optics_source is None:
            raise ValueError(
                "Calibration config must include fit.S_i_hat as a 3-component array "
                "[S1_hat, S2_hat, S3_hat] (or an optics_file with a measured S_i_hat)."
            )
        # Measured state doubles as the nominal state (its S3 sign gives the handedness).
        fit_cfg["S_i_hat"] = optics_source
    fit_s_i_hat = np.asarray(fit_cfg["S_i_hat"], dtype=float)
    if fit_s_i_hat.shape not in {(3,), (wavelengths.size, 3)}:
        raise ValueError(
            f"fit.S_i_hat must have shape (3,) or ({wavelengths.size}, 3), got {fit_s_i_hat.shape}."
        )

    if "blank_frame_file" in config:
        raise ValueError(
            "blank_frame_file has been split: use flat_frame_file for an unpolarised flat (per-angle gain) "
            "and source_blank_frame_file for a fully polarised blank (measures S_i_hat). "
            "Optionally add linear_blank_frame_file (polariser in, quarter-wave plate out)."
        )
    if config.get("source_blank_roi") is not None and config.get("source_blank_frame_file") is None:
        raise ValueError("source_blank_roi requires source_blank_frame_file.")

    fit_cfg.setdefault("max_points", 6000)
    fit_cfg.setdefault("loss", "soft_l1")
    fit_cfg.setdefault("f_scale", 0.05)
    fit_cfg.setdefault("max_nfev", 300)
    fit_cfg.setdefault("seed", 0)
    fit_cfg.setdefault("prior_weight", 0.0)
    fit_cfg["S_i_hat"] = fit_s_i_hat.tolist()

    output_profile = config.get("output_profile", "calibration_profile.json5")
    output_report = config.get("output_report", "calibration_report.md")
    output_diagnostics = config.get("output_diagnostics", "calibration_diagnostics.npz")

    validated = {
        "method": method,
        "wavelengths": wavelengths,
        "thickness": thickness,
        "nu": float(config.get("nu", 1.0)),
        "geometry": geometry_validated,
        "load_steps": normalised_steps,
        "load_zero_tolerance": load_zero_tolerance,
        "optics_profile": optics_profile,
        "optics_file": config.get("optics_file"),
        "dark_frame_file": config.get("dark_frame_file"),
        "flat_frame_file": config.get("flat_frame_file"),
        "flat_roi": config.get("flat_roi"),
        "linear_blank_frame_file": config.get("linear_blank_frame_file"),
        "linear_blank_roi": config.get("linear_blank_roi"),
        "source_blank_frame_file": config.get("source_blank_frame_file"),
        "source_blank_roi": config.get("source_blank_roi"),
        "fit": fit_cfg,
        "output_profile": output_profile,
        "output_report": output_report,
        "output_diagnostics": output_diagnostics,
        "provenance": dict(config.get("provenance", {})),
    }

    return validated


def _build_disk_coordinates(height, width, geometry):
    """Build metric X/Y coordinate grids and ROI masks from geometry config."""
    cx, cy = geometry["center_px"]
    ppm = geometry["pixels_per_meter"]
    R = geometry["radius_m"]

    x = (np.arange(width, dtype=float) - cx) / ppm
    y = (cy - np.arange(height, dtype=float)) / ppm
    X, Y = np.meshgrid(x, y)

    r = np.sqrt(X**2 + Y**2)
    disk_mask = r <= R

    core_mask = r <= geometry["edge_margin_fraction"] * R
    if geometry["contact_exclusion_fraction"] > 0:
        contact_r = geometry["contact_exclusion_fraction"] * R
        top_dist = np.sqrt(X**2 + (Y - R) ** 2)
        bottom_dist = np.sqrt(X**2 + (Y + R) ** 2)
        contact_mask = (top_dist < contact_r) | (bottom_dist < contact_r)
    else:
        contact_mask = np.zeros_like(core_mask)

    roi_mask = core_mask & (~contact_mask)
    return X, Y, disk_mask, roi_mask


def _build_coupon_masks(height, width, geometry):
    """Build coupon gauge masks from pixel ROI configuration."""
    x0, x1, y0, y1 = [int(v) for v in geometry["gauge_roi_px"]]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(
            f"geometry.gauge_roi_px {geometry['gauge_roi_px'].tolist()} is outside image bounds {(height, width)}."
        )

    roi_margin_px = int(geometry.get("roi_margin_px", 0))
    if (x1 - x0) <= 2 * roi_margin_px or (y1 - y0) <= 2 * roi_margin_px:
        raise ValueError("geometry.roi_margin_px is too large for the specified gauge_roi_px.")

    coupon_mask = np.zeros((height, width), dtype=bool)
    coupon_mask[y0:y1, x0:x1] = True

    roi_mask = np.zeros((height, width), dtype=bool)
    roi_mask[(y0 + roi_margin_px) : (y1 - roi_margin_px), (x0 + roi_margin_px) : (x1 - roi_margin_px)] = True

    return coupon_mask, roi_mask


def _coupon_stress_at_points(load, thickness, geometry, n_points):
    """Compute nominal coupon stress components at sampled points."""
    sigma_nominal = float(load) / (thickness * geometry["coupon_width_m"])
    transverse = geometry.get("transverse_stress_ratio", 0.0) * sigma_nominal
    axis = geometry.get("load_axis", "x")

    if axis == "x":
        sigma_xx = np.full(n_points, sigma_nominal, dtype=float)
        sigma_yy = np.full(n_points, transverse, dtype=float)
    else:
        sigma_xx = np.full(n_points, transverse, dtype=float)
        sigma_yy = np.full(n_points, sigma_nominal, dtype=float)
    sigma_xy = np.zeros(n_points, dtype=float)
    return sigma_xx, sigma_yy, sigma_xy


def _load_and_validate_image(path, expected_shape=None):
    """Load an image stack and validate expected dimensions."""
    data, _ = photoelastimetry.io.load_image(path)
    # Support raw 2D Bayer+polarisation frames by demosaicing to [H, W, C, 4].
    if data.ndim == 2:
        data = photoelastimetry.io.split_channels(data)
    if data.ndim == 4:
        data = photoelastimetry.io.collapse_duplicate_green_channel(data)
    data = np.asarray(data, dtype=float)

    if data.ndim != 4 or data.shape[-1] != 4:
        raise ValueError(
            f"Calibration images must have shape [H, W, n_wavelengths, 4]. Got {data.shape} for {path}."
        )

    if expected_shape is not None and data.shape != expected_shape:
        raise ValueError(
            f"All calibration images must share shape {expected_shape}; " f"got {data.shape} for {path}."
        )

    return data


def _build_preview_image(image):
    """Build a 2D preview image from a calibration image stack."""
    if image.ndim == 2:
        return image.astype(float)
    if image.ndim == 4:
        # Use I0 channel and average over wavelengths for a stable preview.
        return np.mean(image[..., 0], axis=2).astype(float)
    raise ValueError(f"Unsupported preview input shape: {image.shape}")


def _fit_circle_from_points(points):
    """Least-squares circle fit from Nx2 point coordinates."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        raise ValueError("At least 3 [x, y] points are required to fit a circle.")

    x = pts[:, 0]
    y = pts[:, 1]
    A = np.column_stack([x, y, np.ones_like(x)])
    b = -(x**2 + y**2)
    params, residuals, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 3:
        raise ValueError("Selected points are degenerate; cannot fit a unique circle.")

    a, b_lin, c = params
    cx = -0.5 * a
    cy = -0.5 * b_lin
    r_sq = cx**2 + cy**2 - c
    if r_sq <= 0:
        raise ValueError("Fitted circle radius is not positive.")
    radius = float(np.sqrt(r_sq))
    return float(cx), float(cy), radius


def _disk_roi_pixel_count(height, width, geometry):
    """Return number of ROI pixels for a disk geometry candidate."""
    _, _, _, roi_mask = _build_disk_coordinates(height, width, geometry)
    return int(np.count_nonzero(roi_mask))


def interactive_geometry_wizard(config):
    """
    Interactively pick geometry from the first load-step image.

    - brazilian_disk: click center, then one edge point on the disk.
    - coupon_test: click top-left then bottom-right gauge ROI corners.
    """
    method = config.get("method", "brazilian_disk")
    if method not in {"brazilian_disk", "coupon_test"}:
        raise ValueError(f"Unsupported method='{method}' for interactive wizard.")

    steps = list(config.get("load_steps", []))
    if len(steps) == 0:
        raise ValueError("Interactive wizard requires at least one load step.")
    first_image = steps[0].get("image_file")
    if first_image is None:
        raise ValueError("First load step must include 'image_file'.")
    if not os.path.exists(first_image):
        raise ValueError(f"Load-step image not found: {first_image}")

    # Use the same preprocessing path as calibration dataset construction so
    # interactive geometry coordinates match model coordinates exactly.
    data = _load_and_validate_image(first_image, expected_shape=None)
    preview = _build_preview_image(data)

    import matplotlib.pyplot as plt

    cfg = deepcopy(config)
    geometry = dict(cfg.get("geometry", {}))

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.subplots_adjust(bottom=0.16)
    ax.imshow(preview, cmap="gray")
    ax.set_title("Calibration Geometry Wizard")
    ax.set_axis_off()
    if method == "brazilian_disk":
        from matplotlib.patches import Circle
        from matplotlib.widgets import Button

        radius_mm = float(geometry.get("radius_mm", 0.0))
        if radius_mm <= 0:
            raise ValueError(
                "geometry.radius_mm is required and must be positive for interactive disk calibration."
            )
        instruction = ax.text(
            0.01,
            0.99,
            "Left-click circumference points (>=3). Right-click to undo.\nClick Done when the overlay circle matches.",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.45, "pad": 4},
        )
        _ = instruction

        points = []
        point_scatter = ax.scatter([], [], c="yellow", s=24)
        circle_patch = Circle((0, 0), radius=1.0, fill=False, edgecolor="cyan", linewidth=2, visible=False)
        ax.add_patch(circle_patch)
        roi_contour = None
        fit_text = ax.text(
            0.01,
            0.05,
            "",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=9,
            color="white",
            bbox={"facecolor": "black", "alpha": 0.45, "pad": 3},
        )

        state = {"accepted": False, "fit": None}

        def _update_overlay():
            nonlocal roi_contour
            if len(points) == 0:
                point_scatter.set_offsets(np.empty((0, 2)))
            else:
                point_scatter.set_offsets(np.asarray(points, dtype=float))
            if len(points) >= 3:
                try:
                    cx, cy, radius_px = _fit_circle_from_points(points)
                    circle_patch.center = (cx, cy)
                    circle_patch.radius = radius_px
                    circle_patch.set_visible(True)
                    radius_m = radius_mm * 1e-3
                    ppm = radius_px / radius_m
                    geom_candidate = {
                        "radius_mm": radius_mm,
                        "radius_px": radius_px,
                        "radius_m": radius_m,
                        "center_px": np.array([cx, cy], dtype=float),
                        "pixels_per_meter": ppm,
                        "edge_margin_fraction": float(geometry.get("edge_margin_fraction", 0.9)),
                        "contact_exclusion_fraction": float(geometry.get("contact_exclusion_fraction", 0.12)),
                    }
                    roi_pixels = _disk_roi_pixel_count(preview.shape[0], preview.shape[1], geom_candidate)
                    fit_text.set_text(
                        f"n={len(points)}  center=({cx:.1f}, {cy:.1f})  radius={radius_px:.1f}px ({radius_mm:.3f} mm)  roi_pixels={roi_pixels}"
                    )
                    state["fit"] = (cx, cy, radius_px, roi_pixels)

                    if roi_contour is not None:
                        for coll in roi_contour.collections:
                            coll.remove()
                    _, _, _, roi_mask = _build_disk_coordinates(
                        preview.shape[0], preview.shape[1], geom_candidate
                    )
                    roi_contour = ax.contour(
                        roi_mask.astype(float), levels=[0.5], colors="lime", linewidths=1.0
                    )
                except ValueError as exc:
                    circle_patch.set_visible(False)
                    fit_text.set_text(str(exc))
                    state["fit"] = None
                    if roi_contour is not None:
                        for coll in roi_contour.collections:
                            coll.remove()
                        roi_contour = None
            else:
                circle_patch.set_visible(False)
                fit_text.set_text("Need at least 3 points.")
                state["fit"] = None
                if roi_contour is not None:
                    for coll in roi_contour.collections:
                        coll.remove()
                    roi_contour = None
            fig.canvas.draw_idle()

        def _on_click(event):
            if event.inaxes != ax or event.xdata is None or event.ydata is None:
                return
            if event.button == 1:
                points.append((float(event.xdata), float(event.ydata)))
            elif event.button == 3 and len(points) > 0:
                points.pop()
            else:
                return
            _update_overlay()

        def _on_done(_event):
            if state["fit"] is None:
                fit_text.set_text("Need a valid circle fit before Done.")
                fig.canvas.draw_idle()
                return
            if state["fit"][3] <= 0:
                fit_text.set_text("ROI is empty for this circle. Add/adjust circumference points.")
                fig.canvas.draw_idle()
                return
            state["accepted"] = True
            plt.close(fig)

        def _on_reset(_event):
            points.clear()
            _update_overlay()

        done_ax = fig.add_axes([0.80, 0.03, 0.16, 0.07])
        done_btn = Button(done_ax, "Done")
        done_btn.on_clicked(_on_done)

        reset_ax = fig.add_axes([0.62, 0.03, 0.16, 0.07])
        reset_btn = Button(reset_ax, "Reset")
        reset_btn.on_clicked(_on_reset)

        fig.canvas.mpl_connect("button_press_event", _on_click)
        _update_overlay()
        plt.show()

        if not state["accepted"] or state["fit"] is None:
            raise ValueError("Interactive selection canceled. Circle was not accepted.")

        cx, cy, radius_px, _roi_pixels = state["fit"]
        geometry["center_px"] = [cx, cy]
        geometry["radius_px"] = radius_px
    else:
        points = plt.ginput(2, timeout=0)
        plt.close(fig)
        if len(points) != 2:
            raise ValueError("Interactive selection canceled. Please provide exactly two clicks.")
        (x0, y0), (x1, y1) = points
        xa, xb = sorted([int(round(x0)), int(round(x1))])
        ya, yb = sorted([int(round(y0)), int(round(y1))])
        if xa == xb or ya == yb:
            raise ValueError("Selected ROI must have non-zero width and height.")
        geometry["gauge_roi_px"] = [xa, xb, ya, yb]

    cfg["geometry"] = geometry
    return cfg


def _prepare_sampling_points(roi_mask, max_points, seed):
    """Select deterministic random sampling points from ROI mask."""
    y_idx, x_idx = np.where(roi_mask)
    n_total = y_idx.size
    if n_total == 0:
        raise ValueError("ROI mask is empty. Check geometry or ROI settings.")

    n_select = min(int(max_points), n_total)
    if n_select <= 0:
        raise ValueError("fit.max_points must be a positive integer.")

    rng = np.random.default_rng(seed)
    if n_select < n_total:
        indices = rng.choice(n_total, size=n_select, replace=False)
        y_idx = y_idx[indices]
        x_idx = x_idx[indices]

    return y_idx, x_idx


def _build_dataset(config):
    """Load calibration images and construct regression dataset."""
    steps = config["load_steps"]
    expected_shape = None
    load_images = []
    loads = []

    for step in steps:
        image = _load_and_validate_image(step["image_file"], expected_shape=expected_shape)
        if expected_shape is None:
            expected_shape = image.shape
        load_images.append(image)
        loads.append(step["load"])

    H, W, n_channels, n_pols = expected_shape
    if n_pols != 4:
        raise ValueError("Calibration expects exactly 4 polariser images per channel.")

    if n_channels != config["wavelengths"].size:
        raise ValueError(
            "Number of image wavelength channels must match config wavelengths. "
            f"Got image channels={n_channels}, wavelengths={config['wavelengths'].size}."
        )

    def _reference(key):
        paths = config.get(key)
        if paths is None:
            return None
        return load_reference(paths, loader=_load_and_validate_image, expected_shape=expected_shape)

    optics = config.get("optics_profile")
    direct_detector = any(
        config.get(key) is not None
        for key in ("dark_frame_file", "flat_frame_file", "linear_blank_frame_file")
    )
    base = None if optics is None else optics["detector_correction"]
    if base is not None and np.asarray(base["gain"]).shape[0] != n_channels:
        raise ValueError("optics_file colour channel count does not match the calibration images.")
    if base is not None and not direct_detector:
        detector_correction = base
    else:
        # Direct references replace only their own part of the optics correction.
        detector_correction = compute_detector_correction(
            n_channels,
            dark=_reference("dark_frame_file"),
            flat=_reference("flat_frame_file"),
            linear_blank=_reference("linear_blank_frame_file"),
            flat_roi=config.get("flat_roi"),
            linear_blank_roi=config.get("linear_blank_roi"),
            base=base,
        )

    source_blank = _reference("source_blank_frame_file")
    if source_blank is None and optics is not None and "S_i_hat" in optics:
        S_i_hat = np.asarray(optics["S_i_hat"], dtype=float)
        source_diagnostics = dict(optics.get("source_measurement", {}), source="measured")
    elif source_blank is not None:
        S_i_hat, source_diagnostics = measure_source_stokes(
            source_blank,
            detector_correction,
            nominal_S_i_hat=config["fit"]["S_i_hat"],
            roi=config.get("source_blank_roi"),
        )
        source_diagnostics["source"] = "measured"
    else:
        S_i_hat = source_stokes_per_channel(config["fit"]["S_i_hat"], n_channels)
        source_diagnostics = {"source": "nominal"}

    corrected_images = [apply_detector_correction(image, detector_correction) for image in load_images]

    if config["method"] == "brazilian_disk":
        X, Y, model_mask, roi_mask = _build_disk_coordinates(H, W, config["geometry"])
        roi_mask = roi_mask & model_mask
    elif config["method"] == "coupon_test":
        X = Y = None
        model_mask, roi_mask = _build_coupon_masks(H, W, config["geometry"])
    else:
        raise ValueError(f"Unsupported method '{config['method']}'.")

    y_idx, x_idx = _prepare_sampling_points(roi_mask, config["fit"]["max_points"], config["fit"]["seed"])

    measured_steps = []
    sigma_xx_steps = []
    sigma_yy_steps = []
    sigma_xy_steps = []

    diagnostic_step_index = int(np.argmax(np.abs(loads)))
    diagnostic_image = corrected_images[diagnostic_step_index]

    for load, image in zip(loads, corrected_images):
        I0 = image[..., 0]
        I45 = image[..., 1]
        I90 = image[..., 2]
        I135 = image[..., 3]
        S0, S1, S2 = compute_stokes_components(I0, I45, I90, I135)
        S1_hat, S2_hat = compute_normalised_stokes(S0, S1, S2)

        measured = np.stack([S1_hat[y_idx, x_idx, :], S2_hat[y_idx, x_idx, :]], axis=-1)
        measured_steps.append(measured)

        if config["method"] == "brazilian_disk":
            sigma_xx, sigma_yy, sigma_xy = diametrical_stress_cartesian(
                X, Y, P=load, R=config["geometry"]["radius_m"]
            )
            sigma_xx_steps.append(sigma_xx[y_idx, x_idx])
            sigma_yy_steps.append(sigma_yy[y_idx, x_idx])
            sigma_xy_steps.append(sigma_xy[y_idx, x_idx])
        else:
            sigma_xx, sigma_yy, sigma_xy = _coupon_stress_at_points(
                load, config["thickness"], config["geometry"], y_idx.size
            )
            sigma_xx_steps.append(sigma_xx)
            sigma_yy_steps.append(sigma_yy)
            sigma_xy_steps.append(sigma_xy)

    dataset = {
        "method": config["method"],
        "wavelengths": config["wavelengths"],
        "nu": config["nu"],
        "thickness": config["thickness"],
        "loads": np.asarray(loads, dtype=float),
        "measured_steps": measured_steps,
        "sigma_xx_steps": sigma_xx_steps,
        "sigma_yy_steps": sigma_yy_steps,
        "sigma_xy_steps": sigma_xy_steps,
        "sample_y": y_idx,
        "sample_x": x_idx,
        "roi_mask": roi_mask,
        "model_mask": model_mask,
        # Backward-compatible key retained for previous diagnostics consumers.
        "disk_mask": model_mask,
        "detector_correction": detector_correction,
        "S_i_hat": S_i_hat,
        "source_diagnostics": source_diagnostics,
        "X": X,
        "Y": Y,
        "geometry": config["geometry"],
        "diagnostic_step_index": diagnostic_step_index,
        "diagnostic_load": float(loads[diagnostic_step_index]),
        "diagnostic_image": diagnostic_image,
    }
    return dataset


def _normalise_s_i_hat(s_i_hat):
    """Project S_i_hat (one state, or one row per channel) to the unit ball."""
    s_i = np.array(s_i_hat, dtype=float)
    if s_i.ndim == 2:
        return np.stack([_normalise_s_i_hat(row) for row in s_i])
    norm = np.linalg.norm(s_i)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=float)
    if norm > 1.0:
        return s_i / norm
    return s_i


def _resolve_fixed_s_i_hat(fit_config, dataset=None):
    """
    Resolve the fixed incoming Stokes state used during calibration.

    A state measured from a source blank (stored on the dataset) takes precedence
    over the nominal ``fit.S_i_hat``. Returns shape (3,) or (n_channels, 3).
    """
    if dataset is not None and dataset.get("source_diagnostics", {}).get("source") == "measured":
        return _normalise_s_i_hat(dataset["S_i_hat"])
    s_i_hat = np.asarray(fit_config["S_i_hat"], dtype=float)
    if s_i_hat.ndim != 1 and s_i_hat.ndim != 2 or s_i_hat.shape[-1] != 3:
        raise ValueError(f"fit.S_i_hat must have shape (3,) or (n_channels, 3), got {s_i_hat.shape}.")
    return _normalise_s_i_hat(s_i_hat)


def calibration_residuals(params, dataset, fixed_s_i_hat):
    """
    Compute calibration residuals for least-squares fitting.

    Parameters
    ----------
    params : ndarray
        1D parameter vector containing one C value per wavelength channel.
    dataset : dict
        Dataset dictionary from `_build_dataset`.
    fixed_s_i_hat : array-like
        Fixed source state used for the forward model.

    Returns
    -------
    ndarray
        1D residual vector.
    """
    wavelengths = dataset["wavelengths"]
    C = np.asarray(params[: wavelengths.size], dtype=float)
    s_i_hat = source_stokes_per_channel(_normalise_s_i_hat(fixed_s_i_hat), wavelengths.size)

    residual_chunks = []
    for measured, sigma_xx, sigma_yy, sigma_xy in zip(
        dataset["measured_steps"],
        dataset["sigma_xx_steps"],
        dataset["sigma_yy_steps"],
        dataset["sigma_xy_steps"],
    ):
        for c, wl in enumerate(wavelengths):
            pred = predict_stokes(
                sigma_xx,
                sigma_yy,
                sigma_xy,
                C[c],
                dataset["nu"],
                dataset["thickness"],
                wl,
                s_i_hat[c],
            )
            residual_chunks.append((pred - measured[:, c, :]).ravel())

    if len(residual_chunks) == 0:
        return np.zeros(1, dtype=float)

    return np.concatenate(residual_chunks, axis=0)


def fit_calibration_parameters(dataset, fit_config):
    """
    Fit C from calibration dataset with fixed S_i_hat.

    Parameters
    ----------
    dataset : dict
        Dataset dictionary from `_build_dataset`.
    fit_config : dict
        Fitting options.

    Returns
    -------
    dict
        Fit results containing estimated C, fixed S_i_hat, metrics, and optimizer state.
    """
    wavelengths = dataset["wavelengths"]
    n_channels = wavelengths.size

    init_c = _as_float_array(
        fit_config.get("initial_C", np.full(n_channels, 3e-9)), expected_length=n_channels, name="initial_C"
    )
    fixed_s_i_hat = _resolve_fixed_s_i_hat(fit_config, dataset)

    c_relative_bounds = fit_config.get("c_relative_bounds")
    if c_relative_bounds is not None:
        if len(c_relative_bounds) != 2:
            raise ValueError("fit.c_relative_bounds must be [lower_factor, upper_factor].")
        lower_factor = float(c_relative_bounds[0])
        upper_factor = float(c_relative_bounds[1])
        if lower_factor <= 0 or upper_factor <= 0 or lower_factor >= upper_factor:
            raise ValueError("fit.c_relative_bounds factors must satisfy 0 < lower < upper.")
        c_lower = np.maximum(init_c * lower_factor, 1e-15)
        c_upper = np.maximum(init_c * upper_factor, c_lower + 1e-15)
    else:
        c_lower = np.full(n_channels, 1e-15)
        c_upper = np.full(n_channels, 1e-4)

    x0 = init_c.copy()
    prior_weight = float(fit_config.get("prior_weight", 0.0))

    def residual_c_only(params):
        residual = calibration_residuals(params, dataset, fixed_s_i_hat=fixed_s_i_hat)
        if prior_weight > 0:
            prior = prior_weight * (params - x0)
            return np.concatenate([residual, prior], axis=0)
        return residual

    result = least_squares(
        residual_c_only,
        x0,
        bounds=(c_lower, c_upper),
        loss=fit_config["loss"],
        f_scale=float(fit_config["f_scale"]),
        max_nfev=int(fit_config["max_nfev"]),
    )
    C_fit = np.asarray(result.x[:n_channels], dtype=float)
    S_fit = fixed_s_i_hat

    residual = result.fun
    fit_metrics = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "cost": float(result.cost),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "n_residuals": int(residual.size),
        "n_samples": int(dataset["sample_y"].size),
        "n_load_steps": int(dataset["loads"].size),
    }

    return {
        "C": C_fit,
        "S_i_hat": S_fit,
        "fit_metrics": fit_metrics,
        "optimizer_result": result,
    }


# ---------------------------------------------------------------------------
# Stage-2 dispersion calibration
# ---------------------------------------------------------------------------


def _dispersion_power_law(wavelengths, C_ref, alpha, lambda_ref=550e-9):
    """Power-law dispersion: C(λ) = C_ref × (λ_ref / λ)^α."""
    return C_ref * (lambda_ref / wavelengths) ** alpha


def _dispersion_cauchy(wavelengths, A, B):
    """Cauchy dispersion: C(λ) = A + B / λ²."""
    return A + B / wavelengths**2


_DISPERSION_MODELS = {
    "power_law": _dispersion_power_law,
    "cauchy": _dispersion_cauchy,
}


def _get_dispersion_fn(model_name):
    """Return dispersion callable by name."""
    if model_name not in _DISPERSION_MODELS:
        raise ValueError(
            f"Unknown dispersion model '{model_name}'. " f"Choose from: {sorted(_DISPERSION_MODELS)}."
        )
    return _DISPERSION_MODELS[model_name]


def _dispersion_residuals(params, dataset, dispersion_fn, s_i_hat):
    """
    Retardance-domain residuals for dispersion calibration.

    For each calibration pixel with analytically known principal stress difference
    Δσ_true, compute the expected per-channel retardance
    Φ[c] = 2π C[c] ν L Δσ_true / λ[c] and the measured wrapped retardance
    δ_wrap[c] ∈ [0, π].  The integer fringe order N = round((Φ − δ_wrap) / π)
    is assigned automatically; the residual Φ − (N·π + δ_wrap) is returned.

    Unlike the Stokes residuals used in Stage 1, this objective is sensitive to
    the dispersion *shape* (C-ratio between channels) even when multiple fringe
    orders are present, because fringe-order crossovers create a sharp signal
    that is unique to the correct C(λ) dispersion curve.
    """
    wavelengths = dataset["wavelengths"]
    nu = float(dataset["nu"])
    L = float(dataset["thickness"])
    C = np.asarray(dispersion_fn(wavelengths, *params), dtype=float)
    factors = 2.0 * np.pi * C * nu * L / wavelengths  # [n_channels]
    s_channels = source_stokes_per_channel(s_i_hat, wavelengths.size)
    general = not _is_ideal_shared_source(s_channels)
    if not general:
        s_i_hat = s_channels[0]

    chunks = []
    for measured, sigma_xx, sigma_yy, sigma_xy in zip(
        dataset["measured_steps"],
        dataset["sigma_xx_steps"],
        dataset["sigma_yy_steps"],
        dataset["sigma_xy_steps"],
    ):
        # measured: [n_pixels, n_channels, 2]
        delta_sigma = np.sqrt((sigma_xx - sigma_yy) ** 2 + 4.0 * sigma_xy**2)  # [n_pixels]
        phi_true = delta_sigma[:, np.newaxis] * factors[np.newaxis, :]  # [n_pixels, n_channels]

        if general:
            # Elliptical / per-channel source: the analytic stress fixes the retarder axis,
            # so compare against the retardances consistent with the measurement on that axis.
            # Channels whose source is parallel to the axis have no candidates and contribute a
            # zero residual (no information), not a spurious one.
            two_theta = np.arctan2(2 * sigma_xy, sigma_xx - sigma_yy)
            n_max = int(np.ceil(np.nanmax(phi_true) / (2 * np.pi))) + 1 if phi_true.size else 1
            cand = _general_retardance_candidates(measured, s_channels, two_theta, n_max)
            diff = np.where(np.isnan(cand), np.inf, np.abs(cand - phi_true[..., np.newaxis]))
            idx = np.argmin(diff, axis=-1)
            nearest = np.take_along_axis(cand, idx[..., np.newaxis], axis=-1)[..., 0]
            residuals = phi_true - np.where(np.isnan(nearest), phi_true, nearest)
        else:
            _, delta_wrap = invert_wrapped_retardance(measured, s_i_hat)  # [n_pixels, n_channels]
            N_best = np.round((phi_true - delta_wrap) / np.pi)
            residuals = phi_true - (N_best * np.pi + delta_wrap)
        chunks.append(residuals.ravel())

    return np.concatenate(chunks) if chunks else np.zeros(1, dtype=float)


def fit_dispersion_parameters(dataset, initial_C, fit_config):
    """
    Fit wavelength dispersion using multi-fringe retardance residuals (Stage 2).

    Whereas Stage 1 (:func:`fit_calibration_parameters`) fits independent per-channel
    C values from Stokes residuals — which is most sensitive at first-order retardances —
    Stage 2 fits a parametric dispersion curve C(λ) from retardance-domain residuals
    that handle multiple fringe orders automatically.  This makes the dispersion shape
    (C-ratio between channels) much better constrained.

    For best results, supply a calibration dataset that spans several fringe orders
    (i.e. a higher load or larger specimen than Stage 1).

    Parameters
    ----------
    dataset : dict
        Dataset from :func:`_build_dataset`.
    initial_C : array-like
        Per-channel C values from Stage 1, used to initialise the dispersion parameters.
    fit_config : dict
        Fit configuration.  Relevant keys:

        - ``dispersion_model`` : ``"power_law"`` (default) or ``"cauchy"``
        - ``lambda_ref`` : reference wavelength in metres (default 550 nm).
          For power law: C(λ_ref) = C_ref.  For Cauchy: the anchored form
          C(λ) = C_ref + dB*(1/λ² − 1/λ_ref²) is used so the scale and
          shape parameters are decoupled.
        - ``S_i_hat``, ``loss``, ``f_scale``, ``max_nfev`` : same as Stage 1.

    Returns
    -------
    dict
        Fit result with keys ``C``, ``S_i_hat``, ``fit_metrics``,
        ``dispersion_model``, ``dispersion_params``, ``lambda_ref``.
    """
    wavelengths = dataset["wavelengths"]
    n_channels = wavelengths.size
    initial_C = _as_float_array(initial_C, expected_length=n_channels, name="initial_C")
    s_i_hat = _resolve_fixed_s_i_hat(fit_config, dataset)

    model_name = fit_config.get("dispersion_model", "power_law")

    if model_name == "power_law":
        lambda_ref = float(fit_config.get("lambda_ref", 550e-9))
        ref_idx = int(np.argmin(np.abs(wavelengths - lambda_ref)))
        c_ref_init = float(initial_C[ref_idx])

        # Estimate initial alpha by log-linear fit to initial_C shape.
        log_scale = np.log(lambda_ref / wavelengths)  # [n_channels]
        log_ratio = np.log(initial_C / c_ref_init)  # [n_channels]
        nonzero = np.abs(log_scale) > 1e-10
        alpha_init = float(np.median(log_ratio[nonzero] / log_scale[nonzero])) if np.any(nonzero) else 0.0

        x0 = np.array([c_ref_init, alpha_init])
        bounds_lower = [1e-15, -5.0]
        bounds_upper = [1e-4, 5.0]

        def dispersion_fn(wl, *p):
            return _dispersion_power_law(wl, p[0], p[1], lambda_ref)

    elif model_name == "cauchy":
        # Anchored Cauchy: C(λ) = C_ref + dB*(1/λ² - 1/λ_ref²)
        # C(λ_ref) = C_ref regardless of dB, so scale and shape decouple
        # (mirrors the power-law reparameterisation).
        lambda_ref = float(fit_config.get("lambda_ref", 550e-9))
        ref_idx = int(np.argmin(np.abs(wavelengths - lambda_ref)))
        c_ref_init = float(initial_C[ref_idx])

        inv_ref_sq = 1.0 / lambda_ref**2
        inv_diff = 1.0 / wavelengths**2 - inv_ref_sq  # [n_channels]
        nonzero_d = np.abs(inv_diff) > 1e-6
        dB_init = (
            float(np.median((initial_C[nonzero_d] - c_ref_init) / inv_diff[nonzero_d]))
            if np.any(nonzero_d)
            else 0.0
        )

        x0 = np.array([c_ref_init, dB_init])
        # Compute dB bounds so C(λ) ≥ 0.01*C_ref for every channel.
        # Positive inv_diff channels: dB < 0 decreases C → lower bound from these.
        # Negative inv_diff channels: dB > 0 decreases C → upper bound from these.
        pos_mask = inv_diff > 0
        neg_mask = inv_diff < 0
        dB_lower = float(-0.99 * c_ref_init / np.max(inv_diff[pos_mask])) if np.any(pos_mask) else -1e-18
        dB_upper = (
            float(0.99 * c_ref_init / np.max(np.abs(inv_diff[neg_mask]))) if np.any(neg_mask) else 1e-18
        )
        bounds_lower = [1e-15, dB_lower]
        bounds_upper = [1e-4, dB_upper]

        def dispersion_fn(wl, *p):  # noqa: E306
            return p[0] + p[1] * (1.0 / wl**2 - inv_ref_sq)

    else:
        raise ValueError(f"Unknown dispersion model '{model_name}'. Choose 'power_law' or 'cauchy'.")

    result = least_squares(
        _dispersion_residuals,
        x0,
        args=(dataset, dispersion_fn, s_i_hat),
        bounds=(bounds_lower, bounds_upper),
        loss=fit_config.get("loss", "soft_l1"),
        f_scale=float(fit_config.get("f_scale", 0.2)),
        max_nfev=int(fit_config.get("max_nfev", 500)),
    )

    C_fit = np.asarray(dispersion_fn(wavelengths, *result.x), dtype=float)
    residual = result.fun

    fit_metrics = {
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "cost": float(result.cost),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "n_residuals": int(residual.size),
        "n_samples": int(dataset["sample_y"].size),
        "n_load_steps": int(dataset["loads"].size),
    }

    return {
        "C": C_fit,
        "S_i_hat": s_i_hat,
        "fit_metrics": fit_metrics,
        "dispersion_model": model_name,
        "dispersion_params": result.x.tolist(),
        "lambda_ref": lambda_ref,
        "optimizer_result": result,
    }


def _write_report(report_path, profile, config):
    """Write a concise markdown report for calibration outcomes."""
    lines = [
        "# Calibration Report",
        "",
        f"- Method: `{profile['method']}`",
        f"- Generated: `{profile['provenance']['generated_utc']}`",
        f"- Wavelengths (m): `{profile['wavelengths']}`",
        f"- C (1/Pa): `{profile['C']}`",
        f"- S_i_hat: `{profile['S_i_hat']}`",
        f"- Source state: `{profile.get('source_measurement', {}).get('source', 'nominal')}`",
        "",
        "## Fit Metrics",
        "",
    ]

    for key, value in profile["fit_metrics"].items():
        lines.append(f"- {key}: `{value}`")

    lines.extend(["", "## Geometry", ""])
    if config["method"] == "brazilian_disk":
        lines.extend(
            [
                f"- radius_mm: `{config['geometry']['radius_mm']}`",
                f"- radius_px: `{config['geometry']['radius_px']}`",
                f"- center_px: `{config['geometry']['center_px'].tolist()}`",
            ]
        )
    else:
        lines.extend(
            [
                f"- gauge_roi_px: `{config['geometry']['gauge_roi_px'].tolist()}`",
                f"- coupon_width_m: `{config['geometry']['coupon_width_m']}`",
                f"- load_axis: `{config['geometry']['load_axis']}`",
                f"- transverse_stress_ratio: `{config['geometry']['transverse_stress_ratio']}`",
            ]
        )

    diagnostics_plot = profile.get("provenance", {}).get("diagnostics_plot_file")
    if diagnostics_plot is not None:
        lines.extend(["", "## Visual Diagnostics", "", f"- diagnostics_plot_file: `{diagnostics_plot}`"])

    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _build_visual_diagnostics(dataset, fit_result):
    """Build measured/predicted diagnostic maps for one representative load step."""
    image = np.asarray(dataset["diagnostic_image"], dtype=float)
    load = float(dataset["diagnostic_load"])
    C = np.asarray(fit_result["C"], dtype=float)
    H, W, n_channels, _ = image.shape
    S_i_hat = source_stokes_per_channel(np.asarray(fit_result["S_i_hat"], dtype=float), n_channels)
    channel = int(min(1, n_channels - 1))

    if dataset["method"] == "brazilian_disk":
        X = dataset["X"]
        Y = dataset["Y"]
        sigma_xx, sigma_yy, sigma_xy = diametrical_stress_cartesian(
            X, Y, P=load, R=dataset["geometry"]["radius_m"]
        )
    else:
        sigma_xx = np.zeros((H, W), dtype=float)
        sigma_yy = np.zeros((H, W), dtype=float)
        sigma_xy = np.zeros((H, W), dtype=float)
        x0, x1, y0, y1 = [int(v) for v in dataset["geometry"]["gauge_roi_px"]]
        sigma_nominal = load / (dataset["thickness"] * dataset["geometry"]["coupon_width_m"])
        transverse = dataset["geometry"].get("transverse_stress_ratio", 0.0) * sigma_nominal
        if dataset["geometry"].get("load_axis", "x") == "x":
            sigma_xx[y0:y1, x0:x1] = sigma_nominal
            sigma_yy[y0:y1, x0:x1] = transverse
        else:
            sigma_xx[y0:y1, x0:x1] = transverse
            sigma_yy[y0:y1, x0:x1] = sigma_nominal

    measured_i0 = image[:, :, channel, 0]
    predicted_s = predict_stokes(
        sigma_xx,
        sigma_yy,
        sigma_xy,
        C[channel],
        dataset["nu"],
        dataset["thickness"],
        dataset["wavelengths"][channel],
        S_i_hat[channel],
    )
    pred_i0, _, _, _ = simulate_four_step_polarimetry(
        sigma_xx,
        sigma_yy,
        sigma_xy,
        C[channel],
        dataset["nu"],
        dataset["thickness"],
        dataset["wavelengths"][channel],
        S_i_hat[channel],
        I0=1.0,
    )

    I0 = image[:, :, channel, 0]
    I45 = image[:, :, channel, 1]
    I90 = image[:, :, channel, 2]
    I135 = image[:, :, channel, 3]
    S0, S1, S2 = compute_stokes_components(I0, I45, I90, I135)
    # Corrected images are in dark-subtracted counts; scale the unit-intensity prediction by S0.
    pred_i0 = pred_i0 * S0
    measured_s1, measured_s2 = compute_normalised_stokes(S0, S1, S2)
    measured_s = np.stack([measured_s1, measured_s2], axis=-1)

    stokes_residual_mag = np.linalg.norm(predicted_s - measured_s, axis=-1)
    i0_residual_abs = np.abs(measured_i0 - pred_i0)
    roi_mask = np.asarray(dataset["roi_mask"], dtype=bool)

    def _mask_to_roi(arr):
        out = np.asarray(arr, dtype=float).copy()
        out[~roi_mask] = np.nan
        return out

    return {
        "channel": channel,
        "measured_i0": _mask_to_roi(measured_i0),
        "predicted_i0": _mask_to_roi(pred_i0),
        "i0_residual_abs": _mask_to_roi(i0_residual_abs),
        "measured_s1": _mask_to_roi(measured_s[..., 0]),
        "predicted_s1": _mask_to_roi(predicted_s[..., 0]),
        "stokes_residual_mag": _mask_to_roi(stokes_residual_mag),
    }


def _write_visual_diagnostics_plot(plot_path, dataset, fit_result):
    """Write a PNG summary of measured vs synthetic calibration fit quality."""
    maps = _build_visual_diagnostics(dataset, fit_result)
    roi_mask = np.asarray(dataset["roi_mask"], dtype=bool)

    y_roi, x_roi = np.where(roi_mask)
    if y_roi.size > 0 and x_roi.size > 0:
        # Crop to the relevant ROI neighborhood to make diagnostics easier to inspect.
        pad = 8
        y0 = max(int(y_roi.min()) - pad, 0)
        y1 = min(int(y_roi.max()) + pad + 1, roi_mask.shape[0])
        x0 = max(int(x_roi.min()) - pad, 0)
        x1 = min(int(x_roi.max()) + pad + 1, roi_mask.shape[1])
        roi_mask_plot = roi_mask[y0:y1, x0:x1]
    else:
        y0 = x0 = 0
        y1, x1 = roi_mask.shape
        roi_mask_plot = roi_mask

    from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
    from matplotlib.figure import Figure

    fig = Figure(figsize=(13, 8), constrained_layout=True)
    FigureCanvas(fig)
    axes = fig.subplots(2, 3)
    entries = [
        ("Measured I0", maps["measured_i0"][y0:y1, x0:x1], "gray"),
        ("Synthetic I0", maps["predicted_i0"][y0:y1, x0:x1], "gray"),
        ("|I0 residual|", maps["i0_residual_abs"][y0:y1, x0:x1], "magma"),
        ("Measured S1_hat", maps["measured_s1"][y0:y1, x0:x1], "coolwarm"),
        ("Synthetic S1_hat", maps["predicted_s1"][y0:y1, x0:x1], "coolwarm"),
        ("Stokes residual magnitude", maps["stokes_residual_mag"][y0:y1, x0:x1], "magma"),
    ]

    for ax, (title, arr, cmap) in zip(axes.ravel(), entries):
        im = ax.imshow(arr, cmap=cmap)
        ax.contour(roi_mask_plot.astype(float), levels=[0.5], colors="w", linewidths=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_axis_off()
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

    fig.suptitle(
        f"Calibration Fit Diagnostics (channel index={maps['channel']}, load={dataset['diagnostic_load']})",
        fontsize=12,
    )
    fig.savefig(plot_path, dpi=160)


def run_calibration(config):
    """
    Run full calibration workflow from config.

    Parameters
    ----------
    config : dict
        Calibration input configuration.

    Returns
    -------
    dict
        Result dictionary containing the calibration profile and metadata.
    """
    cfg = validate_calibration_config(config)
    dataset = _build_dataset(cfg)
    fit_result = fit_calibration_parameters(dataset, cfg["fit"])

    output_profile = cfg["output_profile"]
    output_report = cfg["output_report"]
    output_diagnostics = cfg["output_diagnostics"]
    report_root, report_ext = os.path.splitext(output_report)
    output_diagnostics_plot = f"{report_root}_fit.png" if report_ext else f"{output_report}_fit.png"

    output_dir = os.path.dirname(output_profile)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    for path in (output_report, output_diagnostics, output_diagnostics_plot):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)

    profile_dir = os.path.dirname(output_profile) if os.path.dirname(output_profile) else os.getcwd()

    provenance_steps = [
        {
            "load": float(step["load"]),
            "image_file": _safe_relative_path(step["image_file"], profile_dir),
        }
        for step in cfg["load_steps"]
    ]

    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "optics_file": _safe_relative_path(cfg["optics_file"], profile_dir),
        **{
            key: _relative_reference_paths(cfg[key], profile_dir)
            for key in (
                "dark_frame_file",
                "flat_frame_file",
                "linear_blank_frame_file",
                "source_blank_frame_file",
            )
        },
        "load_steps": provenance_steps,
        "diagnostics_file": _safe_relative_path(output_diagnostics, profile_dir),
        "diagnostics_plot_file": _safe_relative_path(output_diagnostics_plot, profile_dir),
    }
    provenance.update(cfg["provenance"])

    profile = {
        "version": 2,
        "method": cfg["method"],
        "wavelengths": cfg["wavelengths"].tolist(),
        "C": fit_result["C"].tolist(),
        "S_i_hat": fit_result["S_i_hat"].tolist(),
        "detector_correction": dataset["detector_correction"],
        "source_measurement": dataset["source_diagnostics"],
        "fit_metrics": fit_result["fit_metrics"],
        "provenance": provenance,
    }

    with open(output_profile, "w") as f:
        json.dump(profile, f, indent=2)

    _write_visual_diagnostics_plot(output_diagnostics_plot, dataset, fit_result)
    _write_report(output_report, profile, cfg)
    visual_maps = _build_visual_diagnostics(dataset, fit_result)

    np.savez(
        output_diagnostics,
        roi_mask=dataset["roi_mask"],
        model_mask=dataset["model_mask"],
        disk_mask=dataset["disk_mask"],
        sample_y=dataset["sample_y"],
        sample_x=dataset["sample_x"],
        loads=dataset["loads"],
        C=np.asarray(profile["C"], dtype=float),
        S_i_hat=np.asarray(profile["S_i_hat"], dtype=float),
        residual=fit_result["optimizer_result"].fun,
        diagnostic_channel=np.array([visual_maps["channel"]], dtype=int),
        measured_i0=visual_maps["measured_i0"],
        predicted_i0=visual_maps["predicted_i0"],
        i0_residual_abs=visual_maps["i0_residual_abs"],
        measured_s1=visual_maps["measured_s1"],
        predicted_s1=visual_maps["predicted_s1"],
        stokes_residual_mag=visual_maps["stokes_residual_mag"],
    )

    return {
        "profile": profile,
        "profile_file": output_profile,
        "report_file": output_report,
        "diagnostics_file": output_diagnostics,
        "diagnostics_plot_file": output_diagnostics_plot,
    }


# ---------------------------------------------------------------------------
# Optics characterisation (camera + light source, independent of the material)
# ---------------------------------------------------------------------------

OPTICS_REFERENCE_KEYS = (
    "dark_frame_file",
    "flat_frame_file",
    "linear_blank_frame_file",
    "source_blank_frame_file",
)

# Thresholds for the optics checks; deliberately loose, they flag things worth a second look.
GAIN_SPREAD_WARN = 0.10
EFFICIENCY_WARN = 0.90
SOURCE_DOLP_WARN = 0.95
SOURCE_STD_WARN = 0.02


def optics_checks(detector_correction, S_i_hat=None, source_diagnostics=None, nominal_S_i_hat=None):
    """
    Plain-language checks on a detector correction and measured source state.

    Returns
    -------
    list of (level, message)
        ``level`` is ``"ok"``, ``"note"`` or ``"warn"``.
    """
    checks = []
    gain = np.asarray(detector_correction["gain"], dtype=float)
    spread = gain.max(axis=1) - gain.min(axis=1)
    if np.allclose(gain, 1.0):
        checks.append(("note", "No flat field: per-angle gains assumed equal."))
    elif np.any(spread > GAIN_SPREAD_WARN):
        checks.append(
            (
                "warn",
                f"Per-angle gain spread {np.round(spread, 3).tolist()} exceeds {GAIN_SPREAD_WARN}. "
                "Check the flat really is unpolarised at the camera (polariser and QWP removed, "
                "no oblique reflections).",
            )
        )
    else:
        checks.append(("ok", f"Per-angle gain spread per colour: {np.round(spread, 3).tolist()}."))

    D = np.asarray(detector_correction.get("analyser_efficiency", np.ones(gain.shape[0])), dtype=float)
    if np.allclose(D, 1.0):
        checks.append(("note", "No linear blank: analyser efficiency assumed to be 1."))
    elif np.any(D < EFFICIENCY_WARN):
        checks.append(
            (
                "warn",
                f"Analyser efficiency {np.round(D, 3).tolist()} is below {EFFICIENCY_WARN} for some colour. "
                "Check the source polariser, or that the QWP was removed for the linear blank.",
            )
        )
    else:
        checks.append(("ok", f"Analyser efficiency per colour: {np.round(D, 3).tolist()}."))

    if S_i_hat is not None and source_diagnostics is not None:
        S = np.asarray(S_i_hat, dtype=float)
        dolp = np.asarray(source_diagnostics["measured_dolp"], dtype=float)
        std = np.max(np.asarray(source_diagnostics["spatial_std_S1_S2"], dtype=float), axis=-1)
        nominal = source_stokes_per_channel(nominal_S_i_hat if nominal_S_i_hat is not None else S, S.shape[0])
        circular = bool(np.all(np.abs(nominal[:, 2]) > 0.5))
        if circular:
            ell = np.asarray(source_diagnostics["ellipticity_deg"], dtype=float)
            lin = np.linalg.norm(S[:, :2], axis=-1)
            checks.append(
                (
                    "ok" if np.all(lin < 0.1) else "note",
                    f"Circular source: residual linear part {np.round(lin, 3).tolist()} "
                    f"(ellipticity {np.round(ell, 1).tolist()} deg; 45 is perfectly circular). "
                    "The measured state per colour is used, so this is corrected for, not an error.",
                )
            )
        else:
            if np.any(dolp < SOURCE_DOLP_WARN):
                checks.append(
                    (
                        "warn",
                        f"Linear source DoLP {np.round(dolp, 3).tolist()} is below {SOURCE_DOLP_WARN}. "
                        "Something depolarises or adds ellipticity (bath walls, fluid, stray light), "
                        "or no linear blank was given.",
                    )
                )
            else:
                checks.append(("ok", f"Linear source DoLP per colour: {np.round(dolp, 3).tolist()}."))
        if np.any(std > SOURCE_STD_WARN):
            checks.append(
                (
                    "warn",
                    f"Source state varies across the blank ROI (std of S1/S2 up to {np.round(std, 3).tolist()}). "
                    "Use a blank ROI close to the region you analyse, or a smaller ROI.",
                )
            )
        else:
            checks.append(("ok", f"Source state uniform across the ROI (std {np.round(std, 3).tolist()})."))
    else:
        checks.append(("note", "No source blank: S_i_hat must be measured per experiment (blank_roi)."))
    return checks


def characterise_optics(config):
    """
    Characterise the camera and light source from reference images.

    Parameters
    ----------
    config : dict
        ``dark_frame_file``, ``flat_frame_file`` (+ ``flat_roi``), ``linear_blank_frame_file``
        (+ ``linear_blank_roi``), ``source_blank_frame_file`` (+ ``source_blank_roi``), nominal
        ``S_i_hat`` (required with a source blank), and ``output_profile`` / ``output_report``.
        Each file key takes a path or a list of paths to average.

    Returns
    -------
    dict
        ``profile`` (written as JSON), ``checks``, ``profile_file`` and ``report_file``.
    """
    if not any(config.get(key) for key in OPTICS_REFERENCE_KEYS):
        raise ValueError(f"Provide at least one of {list(OPTICS_REFERENCE_KEYS)}.")

    refs = {
        key: load_reference(config[key], loader=_load_and_validate_image) if config.get(key) else None
        for key in OPTICS_REFERENCE_KEYS
    }
    shapes = {key: ref.shape for key, ref in refs.items() if ref is not None}
    if len({shape for shape in shapes.values()}) > 1:
        raise ValueError(f"All reference images must share one shape; got {shapes}.")
    n_channels = next(iter(shapes.values()))[2]

    correction = compute_detector_correction(
        n_channels,
        dark=refs["dark_frame_file"],
        flat=refs["flat_frame_file"],
        linear_blank=refs["linear_blank_frame_file"],
        flat_roi=config.get("flat_roi"),
        linear_blank_roi=config.get("linear_blank_roi"),
    )

    S_i_hat = diagnostics = None
    nominal = config.get("S_i_hat")
    if refs["source_blank_frame_file"] is not None:
        if nominal is None:
            raise ValueError("S_i_hat (nominal, e.g. [0, 0, 1]) is required with source_blank_frame_file.")
        S_i_hat, diagnostics = measure_source_stokes(
            refs["source_blank_frame_file"],
            correction,
            nominal_S_i_hat=nominal,
            roi=config.get("source_blank_roi"),
        )
        diagnostics["source"] = "measured"

    nominal_channels = None if nominal is None else source_stokes_per_channel(nominal, n_channels)
    checks = optics_checks(correction, S_i_hat, diagnostics, nominal_channels)

    output_profile = config.get("output_profile", "optics_profile.json")
    output_report = config.get("output_report", os.path.splitext(output_profile)[0] + "_report.md")
    for path in (output_profile, output_report):
        folder = os.path.dirname(path)
        if folder:
            os.makedirs(folder, exist_ok=True)
    profile_dir = os.path.dirname(output_profile) or os.getcwd()

    profile = {
        "version": 1,
        "kind": "optics",
        "detector_correction": correction,
        "nominal_S_i_hat": nominal,
        "provenance": {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            **{key: _relative_reference_paths(config.get(key), profile_dir) for key in OPTICS_REFERENCE_KEYS},
            **{key: config.get(key) for key in ("flat_roi", "linear_blank_roi", "source_blank_roi")},
            **dict(config.get("provenance", {})),
        },
    }
    if S_i_hat is not None:
        profile["S_i_hat"] = S_i_hat.tolist()
        profile["source_measurement"] = diagnostics

    with open(output_profile, "w") as f:
        json.dump(profile, f, indent=2)
    _write_optics_report(output_report, profile, checks)

    return {
        "profile": profile,
        "checks": checks,
        "profile_file": output_profile,
        "report_file": output_report,
    }


def _write_optics_report(path, profile, checks):
    corr = profile["detector_correction"]
    marks = {"ok": "OK", "note": "NOTE", "warn": "WARN"}
    lines = ["# Optics Characterisation", "", f"- Generated: `{profile['provenance']['generated_utc']}`", ""]
    lines += ["## Checks", ""] + [f"- **{marks[level]}**: {msg}" for level, msg in checks]
    lines += ["", "## Detector correction", ""]
    lines.append(f"- Dark offset [colour][0, 45, 90, 135]: `{np.round(corr['offset'], 3).tolist()}`")
    lines.append(f"- Relative gain [colour][0, 45, 90, 135]: `{np.round(corr['gain'], 4).tolist()}`")
    lines.append(f"- Analyser efficiency per colour: `{np.round(corr['analyser_efficiency'], 4).tolist()}`")
    aolp = corr.get("diagnostics", {}).get("linear_blank_aolp_deg")
    if aolp is not None:
        lines.append(f"- Source polariser angle seen by camera (deg): `{np.round(aolp, 2).tolist()}`")
    if "S_i_hat" in profile:
        diag = profile["source_measurement"]
        lines += ["", "## Source state", ""]
        lines.append(f"- Nominal S_i_hat: `{profile['nominal_S_i_hat']}`")
        lines.append(f"- Measured S_i_hat [colour][S1, S2, S3]: `{np.round(profile['S_i_hat'], 4).tolist()}`")
        lines.append(f"- Ellipticity per colour (deg): `{np.round(diag['ellipticity_deg'], 2).tolist()}`")
        lines.append(f"- Measured DoLP per colour: `{np.round(diag['measured_dolp'], 4).tolist()}`")
        lines.append(
            f"- Spatial std of S1, S2 per colour: `{np.round(diag['spatial_std_S1_S2'], 4).tolist()}`"
        )
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def load_optics_profile(path):
    """Load and validate an optics profile written by :func:`characterise_optics`."""
    if not os.path.exists(path):
        raise ValueError(f"Optics file not found: {path}")
    with open(path, "r") as f:
        profile = json5.load(f)
    if profile.get("kind") != "optics" or "detector_correction" not in profile:
        raise ValueError(
            f"{path} is not an optics profile (expected kind 'optics' with detector_correction)."
        )
    corr = profile["detector_correction"]
    n_channels = np.asarray(corr["gain"], dtype=float).shape[0]
    for key in ("offset", "gain"):
        if np.asarray(corr[key], dtype=float).shape != (n_channels, 4):
            raise ValueError(f"Optics profile detector_correction.{key} must have shape ({n_channels}, 4).")
    if "S_i_hat" in profile and np.asarray(profile["S_i_hat"]).shape != (n_channels, 3):
        raise ValueError(f"Optics profile S_i_hat must have shape ({n_channels}, 3).")
    return profile

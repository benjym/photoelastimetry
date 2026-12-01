import json
from pathlib import Path

import numpy as np
import pytest

from photoelastimetry import calibrate, io, reference
from photoelastimetry.generate.disk import diametrical_stress_cartesian
from photoelastimetry.image import simulate_four_step_polarimetry


def _make_synthetic_calibration_case(
    tmp_path, noise_scale=0.0, inconsistent_shapes=False, source_state=None, load_scale=1.0
):
    height, width = 34, 34
    thickness = 0.01
    wavelengths = np.array([650e-9, 550e-9, 450e-9], dtype=float)
    c_true = np.array([2.2e-9, 2.5e-9, 2.8e-9], dtype=float)
    s_true = np.array([0.82, 0.18, 0.0] if source_state is None else source_state, dtype=float)

    radius_m = 0.008
    pixels_per_meter = 1800.0
    cx = width / 2.0
    cy = height / 2.0

    x = (np.arange(width) - cx) / pixels_per_meter
    y = (cy - np.arange(height)) / pixels_per_meter
    X, Y = np.meshgrid(x, y)
    disk_mask = X**2 + Y**2 <= radius_m**2

    loads = [0.0, 2.0, 4.0, 6.0, 8.0]

    # Per-channel/per-polariser detector model: corrected = (raw - offset) * scale
    offset = np.array(
        [
            [0.03, 0.032, 0.031, 0.029],
            [0.028, 0.030, 0.029, 0.027],
            [0.034, 0.036, 0.033, 0.032],
        ],
        dtype=float,
    )
    scale = np.array(
        [
            [0.95, 0.98, 0.97, 0.96],
            [0.92, 0.94, 0.93, 0.95],
            [0.90, 0.91, 0.89, 0.92],
        ],
        dtype=float,
    )

    dark = np.broadcast_to(offset[np.newaxis, np.newaxis, :, :], (height, width, 3, 4)).copy()
    blank = np.broadcast_to(
        (offset + 1.0 / scale)[np.newaxis, np.newaxis, :, :], (height, width, 3, 4)
    ).copy()

    if noise_scale > 0.0:
        rng = np.random.default_rng(42)
        dark += rng.normal(scale=0.02 * noise_scale, size=dark.shape)
        blank += rng.normal(scale=0.02 * noise_scale, size=blank.shape)

    dark_file = tmp_path / "dark.npy"
    blank_file = tmp_path / "blank.npy"
    io.save_image(str(dark_file), dark.astype(np.float32))
    io.save_image(str(blank_file), blank.astype(np.float32))

    load_steps = []
    rng = np.random.default_rng(123)

    for idx, load in enumerate(loads):
        sigma_xx, sigma_yy, sigma_xy = diametrical_stress_cartesian(X, Y, P=load, R=radius_m)

        corrected = np.zeros((height, width, 3, 4), dtype=float)
        for c, wl in enumerate(wavelengths):
            i0, i45, i90, i135 = simulate_four_step_polarimetry(
                sigma_xx,
                sigma_yy,
                sigma_xy,
                c_true[c],
                1.0,
                thickness,
                wl,
                s_true,
            )
            corrected[:, :, c, 0] = i0
            corrected[:, :, c, 1] = i45
            corrected[:, :, c, 2] = i90
            corrected[:, :, c, 3] = i135

        # Outside disk behaves like unstressed background.
        corrected[~disk_mask, :, :] = 1.0

        raw = corrected / scale[np.newaxis, np.newaxis, :, :] + offset[np.newaxis, np.newaxis, :, :]
        if noise_scale > 0.0:
            raw += rng.normal(scale=noise_scale, size=raw.shape)

        if inconsistent_shapes and idx == len(loads) - 1:
            raw = raw[:-1, :, :, :]

        image_file = tmp_path / f"load_{idx}.npy"
        io.save_image(str(image_file), raw.astype(np.float32))
        load_steps.append({"load": float(load_scale * load), "image_file": str(image_file)})

    config = {
        "method": "brazilian_disk",
        "wavelengths": wavelengths.tolist(),
        "thickness": thickness,
        "nu": 1.0,
        "geometry": {
            "radius_mm": radius_m * 1e3,
            "radius_px": radius_m * pixels_per_meter,
            "center_px": [cx, cy],
            "edge_margin_fraction": 0.8,
            "contact_exclusion_fraction": 0.35,
        },
        "load_steps": load_steps,
        "dark_frame_file": str(dark_file),
        "flat_frame_file": str(blank_file),
        "fit": {
            "max_points": 1500,
            "seed": 11,
            "loss": "soft_l1",
            "f_scale": 0.05,
            "max_nfev": 250,
            "prior_weight": 10000.0 if noise_scale > 0.0 else 0.0,
            "c_relative_bounds": [0.5, 2.0] if noise_scale > 0.0 else None,
            "initial_C": [2.0e-9, 2.0e-9, 2.0e-9],
            "S_i_hat": s_true.tolist(),
        },
        "output_profile": str(tmp_path / "calibration_profile.json5"),
        "output_report": str(tmp_path / "calibration_report.md"),
        "output_diagnostics": str(tmp_path / "calibration_diagnostics.npz"),
    }

    return config, c_true, s_true


def test_fit_circle_from_points_recovers_known_circle():
    cx, cy, r = 12.0, -3.0, 5.0
    theta = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    points = np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)])

    fit_cx, fit_cy, fit_r = calibrate._fit_circle_from_points(points)

    assert np.isclose(fit_cx, cx, atol=1e-6)
    assert np.isclose(fit_cy, cy, atol=1e-6)
    assert np.isclose(fit_r, r, atol=1e-6)


def test_disk_roi_pixel_count_positive_for_valid_geometry():
    geometry = {
        "radius_m": 0.01,
        "center_px": np.array([50.0, 50.0]),
        "pixels_per_meter": 5000.0,
        "edge_margin_fraction": 0.9,
        "contact_exclusion_fraction": 0.12,
    }
    roi_pixels = calibrate._disk_roi_pixel_count(120, 120, geometry)
    assert roi_pixels > 0


def test_load_and_validate_image_raw_returns_demosaiced_shape(tmp_path):
    recording_dir = Path(tmp_path) / "recording"
    frame_dir = recording_dir / "0000000"
    frame_dir.mkdir(parents=True)

    raw = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    raw_file = frame_dir / "frame0000000000.raw"
    raw.tofile(raw_file)
    (recording_dir / "recordingMetadata.json").write_text(
        json.dumps({"width": 16, "height": 16, "pixelFormat": 17301513})
    )

    image = calibrate._load_and_validate_image(str(raw_file), expected_shape=None)
    preview = calibrate._build_preview_image(image)

    assert image.shape == (4, 4, 3, 4)
    assert preview.shape == (4, 4)


def test_build_dataset_accepts_raw_recording_directory_load_steps(tmp_path):
    recording_dir = Path(tmp_path) / "recording"
    frame_dir = recording_dir / "0000000"
    frame_dir.mkdir(parents=True)

    raw = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    (recording_dir / "recordingMetadata.json").write_text(
        json.dumps({"width": 16, "height": 16, "pixelFormat": 17301513})
    )
    raw.tofile(frame_dir / "frame0000000000.raw")

    config = {
        "method": "brazilian_disk",
        "wavelengths": [650, 550, 450],
        "thickness": 0.01,
        "geometry": {
            "radius_mm": 1.0,
            "radius_px": 4.0,
            "center_px": [2.0, 2.0],
        },
        "load_steps": [
            {"image_file": str(recording_dir), "load": 0.0},
            {"image_file": str(recording_dir), "load": 1.0},
            {"image_file": str(recording_dir), "load": 2.0},
            {"image_file": str(recording_dir), "load": 3.0},
        ],
        "fit": {"S_i_hat": [1.0, 0.0, 0.0]},
    }

    validated = calibrate.validate_calibration_config(config)
    dataset = calibrate._build_dataset(validated)

    assert dataset["loads"].shape == (4,)
    assert dataset["diagnostic_image"].shape == (4, 4, 3, 4)
    assert dataset["measured_steps"][0].shape[-2:] == (3, 2)


def _make_synthetic_coupon_case(tmp_path, noise_scale=0.0, source_state=None, load_scale=1.0):
    height, width = 30, 42
    thickness = 0.01
    coupon_width_m = 0.012
    wavelengths = np.array([650e-9, 550e-9, 450e-9], dtype=float)
    c_true = np.array([2.4e-9, 2.7e-9, 3.1e-9], dtype=float)
    s_true = np.array([0.88, 0.12, 0.0] if source_state is None else source_state, dtype=float)

    # [x0, x1, y0, y1]
    gauge_roi = np.array([10, 32, 8, 22], dtype=int)
    x0, x1, y0, y1 = gauge_roi.tolist()
    roi_mask = np.zeros((height, width), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True

    loads = [0.0, 40.0, 80.0, 120.0, 160.0]

    offset = np.array(
        [
            [0.020, 0.021, 0.022, 0.019],
            [0.023, 0.024, 0.025, 0.022],
            [0.018, 0.019, 0.020, 0.021],
        ],
        dtype=float,
    )
    scale = np.array(
        [
            [0.93, 0.94, 0.95, 0.92],
            [0.91, 0.92, 0.93, 0.90],
            [0.96, 0.95, 0.94, 0.97],
        ],
        dtype=float,
    )

    dark = np.broadcast_to(offset[np.newaxis, np.newaxis, :, :], (height, width, 3, 4)).copy()
    blank = np.broadcast_to(
        (offset + 1.0 / scale)[np.newaxis, np.newaxis, :, :], (height, width, 3, 4)
    ).copy()

    dark_file = tmp_path / "coupon_dark.npy"
    blank_file = tmp_path / "coupon_blank.npy"

    rng = np.random.default_rng(314)
    if noise_scale > 0.0:
        dark += rng.normal(scale=0.02 * noise_scale, size=dark.shape)
        blank += rng.normal(scale=0.02 * noise_scale, size=blank.shape)

    io.save_image(str(dark_file), dark.astype(np.float32))
    io.save_image(str(blank_file), blank.astype(np.float32))

    load_steps = []
    for idx, load in enumerate(loads):
        sigma = load / (thickness * coupon_width_m)
        sigma_xx = np.full((height, width), sigma, dtype=float)
        sigma_yy = np.zeros((height, width), dtype=float)
        sigma_xy = np.zeros((height, width), dtype=float)

        corrected = np.zeros((height, width, 3, 4), dtype=float)
        for c, wl in enumerate(wavelengths):
            i0, i45, i90, i135 = simulate_four_step_polarimetry(
                sigma_xx, sigma_yy, sigma_xy, c_true[c], 1.0, thickness, wl, s_true
            )
            corrected[:, :, c, 0] = i0
            corrected[:, :, c, 1] = i45
            corrected[:, :, c, 2] = i90
            corrected[:, :, c, 3] = i135

        corrected[~roi_mask, :, :] = 1.0
        raw = corrected / scale[np.newaxis, np.newaxis, :, :] + offset[np.newaxis, np.newaxis, :, :]
        if noise_scale > 0.0:
            raw += rng.normal(scale=noise_scale, size=raw.shape)

        image_file = tmp_path / f"coupon_load_{idx}.npy"
        io.save_image(str(image_file), raw.astype(np.float32))
        load_steps.append({"load": float(load_scale * load), "image_file": str(image_file)})

    config = {
        "method": "coupon_test",
        "wavelengths": wavelengths.tolist(),
        "thickness": thickness,
        "nu": 1.0,
        "geometry": {
            "gauge_roi_px": gauge_roi.tolist(),
            "coupon_width_m": coupon_width_m,
            "load_axis": "x",
            "transverse_stress_ratio": 0.0,
            "roi_margin_px": 1,
        },
        "load_steps": load_steps,
        "dark_frame_file": str(dark_file),
        "flat_frame_file": str(blank_file),
        "fit": {
            "max_points": 800,
            "seed": 3,
            "loss": "soft_l1",
            "f_scale": 0.05,
            "max_nfev": 200,
            "initial_C": [2.2e-9, 2.6e-9, 3.0e-9],
            "S_i_hat": s_true.tolist(),
            "c_relative_bounds": [0.8, 1.2] if noise_scale > 0.0 else None,
            "prior_weight": 8000.0 if noise_scale > 0.0 else 0.0,
        },
        "output_profile": str(tmp_path / "coupon_calibration_profile.json5"),
        "output_report": str(tmp_path / "coupon_calibration_report.md"),
        "output_diagnostics": str(tmp_path / "coupon_calibration_diagnostics.npz"),
    }
    return config, c_true, s_true


def test_calibration_residuals_near_zero_for_noiseless_data(tmp_path):
    config, c_true, s_true = _make_synthetic_calibration_case(tmp_path)
    validated = calibrate.validate_calibration_config(config)
    dataset = calibrate._build_dataset(validated)

    residual = calibrate.calibration_residuals(c_true, dataset, fixed_s_i_hat=s_true)

    assert residual.ndim == 1
    assert np.sqrt(np.mean(residual**2)) < 1e-6


@pytest.mark.parametrize(
    ("noise_scale", "source_state"),
    [
        (0.0, [0.82, 0.18, 0.0]),
        (5e-5, [0.82, 0.18, 0.0]),
        (0.0, [0.2, 0.1, np.sqrt(0.95)]),
        (5e-5, [0.2, 0.1, np.sqrt(0.95)]),
    ],
)
def test_fit_recovers_c_with_fixed_s_i_hat_from_synthetic_disk_data(tmp_path, noise_scale, source_state):
    config, c_true, s_true = _make_synthetic_calibration_case(
        tmp_path, noise_scale=noise_scale, source_state=source_state
    )
    result = calibrate.run_calibration(config)
    profile = result["profile"]

    c_fit = np.asarray(profile["C"], dtype=float)
    s_fit = np.asarray(profile["S_i_hat"], dtype=float)

    assert np.allclose(c_fit, c_true, rtol=0.25, atol=0.0)
    assert np.allclose(s_fit, calibrate._normalise_s_i_hat(s_true), atol=1e-12)
    assert profile["fit_metrics"]["success"]


def test_flat_correction_preserves_normalised_stokes():
    rng = np.random.default_rng(4)
    corrected_true = rng.uniform(0.1, 1.0, size=(7, 9, 3, 4))
    offset = np.array([[0.01, 0.02, 0.03, 0.04], [0.02, 0.03, 0.04, 0.05], [0.03, 0.04, 0.05, 0.06]])
    scale = np.array([[0.9, 0.85, 0.88, 0.91], [0.95, 0.93, 0.94, 0.92], [0.87, 0.89, 0.86, 0.90]])

    raw = corrected_true / scale[np.newaxis, np.newaxis, :, :] + offset[np.newaxis, np.newaxis, :, :]
    dark = np.broadcast_to(offset[np.newaxis, np.newaxis, :, :], raw.shape)
    flat = np.broadcast_to((offset + 1.0 / scale)[np.newaxis, np.newaxis, :, :], raw.shape)

    correction = reference.compute_detector_correction(dark=dark, flat=flat)
    corrected = calibrate.apply_blank_correction(raw, correction)

    # Gains are relative, so the result equals the truth up to one factor per channel.
    ratio = corrected / corrected_true
    assert np.allclose(ratio, ratio[:1, :1, :, :1], rtol=1e-9)


def test_validation_errors_for_bad_configuration(tmp_path):
    config, _, _ = _make_synthetic_calibration_case(tmp_path)

    no_noload = dict(config)
    no_noload["load_steps"] = [dict(step, load=abs(step["load"]) + 1.0) for step in config["load_steps"]]
    with pytest.warns(UserWarning, match="no-load"):
        validated_no_noload = calibrate.validate_calibration_config(no_noload)
    assert len(validated_no_noload["load_steps"]) == len(no_noload["load_steps"])

    bad_geometry = dict(config)
    bad_geometry["geometry"] = dict(config["geometry"])
    bad_geometry["geometry"]["radius_mm"] = -0.1
    with pytest.raises(ValueError, match="radius_mm"):
        calibrate.validate_calibration_config(bad_geometry)

    short_steps = dict(config)
    short_steps["load_steps"] = config["load_steps"][:3]
    with pytest.warns(UserWarning, match="at least 4 load_steps"):
        validated_short = calibrate.validate_calibration_config(short_steps)
    assert len(validated_short["load_steps"]) == 3

    empty_steps = dict(config)
    empty_steps["load_steps"] = []
    with pytest.raises(ValueError, match="at least one load_step"):
        calibrate.validate_calibration_config(empty_steps)

    missing_s_i_hat = dict(config)
    missing_s_i_hat["fit"] = dict(config["fit"])
    missing_s_i_hat["fit"].pop("S_i_hat")
    with pytest.raises(ValueError, match="fit.S_i_hat"):
        calibrate.validate_calibration_config(missing_s_i_hat)

    legacy_s_i_hat = dict(config)
    legacy_s_i_hat["fit"] = dict(config["fit"])
    legacy_s_i_hat["fit"].pop("S_i_hat")
    legacy_s_i_hat["fit"]["initial_S_i_hat"] = [0.8, 0.1, 0.0]
    with pytest.raises(ValueError, match="initial_S_i_hat"):
        calibrate.validate_calibration_config(legacy_s_i_hat)


def test_validation_without_noload_still_accepts_explicit_s_i_hat(tmp_path):
    config, _, _ = _make_synthetic_calibration_case(tmp_path)
    config["load_steps"] = [
        dict(step, load=float(index + 1)) for index, step in enumerate(config["load_steps"][:3])
    ]

    with pytest.warns(UserWarning, match="no-load"):
        validated = calibrate.validate_calibration_config(config)

    dataset = calibrate._build_dataset(validated)

    assert dataset["loads"].shape == (3,)
    assert np.allclose(
        np.asarray(validated["fit"]["S_i_hat"], dtype=float), np.asarray(config["fit"]["S_i_hat"])
    )


def test_validation_error_for_inconsistent_image_shapes(tmp_path):
    config, _, _ = _make_synthetic_calibration_case(tmp_path, inconsistent_shapes=True)
    validated = calibrate.validate_calibration_config(config)

    with pytest.raises(ValueError, match="share shape"):
        calibrate._build_dataset(validated)


def test_end_to_end_writes_profile_report_and_diagnostics(tmp_path):
    config, _, _ = _make_synthetic_calibration_case(tmp_path)
    result = calibrate.run_calibration(config)

    assert Path(result["profile_file"]).exists()
    assert Path(result["report_file"]).exists()
    assert Path(result["diagnostics_file"]).exists()
    assert Path(result["diagnostics_plot_file"]).exists()

    with open(result["profile_file"], "r") as f:
        profile = json.load(f)

    required_keys = {
        "version",
        "method",
        "wavelengths",
        "C",
        "S_i_hat",
        "detector_correction",
        "source_measurement",
        "fit_metrics",
        "provenance",
    }
    assert required_keys.issubset(profile.keys())

    diagnostics = np.load(result["diagnostics_file"])
    roi_mask = diagnostics["roi_mask"].astype(bool)
    measured_i0 = diagnostics["measured_i0"]
    stokes_residual_mag = diagnostics["stokes_residual_mag"]
    assert np.all(np.isnan(measured_i0[~roi_mask]))
    assert np.all(np.isnan(stokes_residual_mag[~roi_mask]))

    loaded = calibrate.load_calibration_profile(result["profile_file"])
    assert loaded["method"] == "brazilian_disk"


def test_coupon_test_end_to_end_fit_and_profile(tmp_path):
    config, c_true, s_true = _make_synthetic_coupon_case(tmp_path)
    result = calibrate.run_calibration(config)
    profile = result["profile"]

    assert profile["method"] == "coupon_test"
    assert np.allclose(np.asarray(profile["C"], dtype=float), c_true, rtol=0.2, atol=0.0)
    assert np.allclose(np.asarray(profile["S_i_hat"], dtype=float), s_true, atol=1e-12)
    assert profile["fit_metrics"]["success"]

    loaded = calibrate.load_calibration_profile(result["profile_file"])
    assert loaded["method"] == "coupon_test"


def test_coupon_validation_requires_coupon_geometry_fields(tmp_path):
    config, _, _ = _make_synthetic_coupon_case(tmp_path)
    bad = dict(config)
    bad["geometry"] = dict(config["geometry"])
    bad["geometry"].pop("coupon_width_m")

    with pytest.raises(ValueError, match="coupon_width_m"):
        calibrate.validate_calibration_config(bad)


@pytest.mark.parametrize("noise_scale", [0.0, 5e-5])
def test_coupon_calibration_recovers_c_with_fixed_circular_source(tmp_path, noise_scale):
    config, c_true, s_true = _make_synthetic_coupon_case(
        tmp_path, noise_scale=noise_scale, source_state=[0.0, 0.0, 1.0], load_scale=0.5
    )
    result = calibrate.run_calibration(config)
    profile = result["profile"]

    assert np.allclose(np.asarray(profile["C"], dtype=float), c_true, rtol=0.25, atol=0.0)
    assert np.allclose(np.asarray(profile["S_i_hat"], dtype=float), s_true, atol=1e-12)
    assert profile["fit_metrics"]["success"]

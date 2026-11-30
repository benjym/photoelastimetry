"""Tests for detector/source reference corrections and the general-source inversion."""

import numpy as np
import pytest

from photoelastimetry import calibrate, io, reference
from photoelastimetry.generate.disk import diametrical_stress_cartesian
from photoelastimetry.image import mueller_matrix, predict_stokes
from photoelastimetry.seeding import (
    invert_general_source,
    phase_decomposed_seeding,
    source_stokes_per_channel,
)

WAVELENGTHS = np.array([650e-9, 550e-9, 450e-9])
C_TRUE = np.array([2.2e-9, 2.5e-9, 2.8e-9])
THICKNESS = 0.01

OFFSET = np.array([[11.0, 12.0, 10.5, 11.5], [9.0, 9.5, 10.0, 9.2], [13.0, 12.5, 12.0, 13.5]])
GAIN = np.array([[1.00, 0.96, 1.05, 1.01], [0.98, 1.03, 0.97, 1.02], [1.04, 0.95, 1.02, 0.99]])
EFFICIENCY = np.array([0.97, 0.985, 0.93])
ANGLES = np.deg2rad([0.0, 45.0, 90.0, 135.0])


def qwp_source(wavelengths=WAVELENGTHS, design=550e-9, handedness=1.0):
    """Horizontal polariser then a quarter-wave plate at 45 deg designed for `design` wavelength."""
    gamma = 0.5 * np.pi * design / np.asarray(wavelengths)
    return np.stack([np.cos(gamma), np.zeros_like(gamma), handedness * np.sin(gamma)], axis=-1)


def camera(stokes, intensity=1000.0, gain=GAIN, offset=OFFSET, efficiency=EFFICIENCY):
    """Raw [..., C, 4] intensities from Stokes [..., C, 3] (S1, S2, S3 normalised, S0 = 1)."""
    s1 = stokes[..., 0, np.newaxis]
    s2 = stokes[..., 1, np.newaxis]
    D = efficiency[:, np.newaxis]
    ideal = 0.5 * intensity * (1 + D * (s1 * np.cos(2 * ANGLES) + s2 * np.sin(2 * ANGLES)))
    return gain * ideal + offset


def frame(stokes_per_channel, shape=(6, 7)):
    return np.broadcast_to(camera(np.asarray(stokes_per_channel)), shape + (3, 4)).copy()


def disk_stokes(source, load=40.0, size=40, radius=0.008):
    ppm = size / (2.2 * radius)
    coords = (np.arange(size) - size / 2 + 0.5) / ppm
    X, Y = np.meshgrid(coords, -coords)
    mask = X**2 + Y**2 <= (0.85 * radius) ** 2
    sxx, syy, sxy = diametrical_stress_cartesian(X, Y, P=load, R=radius)
    sxx, syy, sxy = (np.where(mask, s, 0.0) for s in (sxx, syy, sxy))
    out = np.zeros((size, size, 3, 3))
    for c in range(3):
        theta = 0.5 * np.arctan2(2 * sxy, sxx - syy)
        delta = 2 * np.pi * C_TRUE[c] * THICKNESS / WAVELENGTHS[c] * np.sqrt((sxx - syy) ** 2 + 4 * sxy**2)
        M = mueller_matrix(theta, delta)
        out[:, :, c] = np.einsum("...ij,j->...i", M, np.r_[1.0, source[c]])[..., 1:]
    delta_sigma = np.sqrt((sxx - syy) ** 2 + 4 * sxy**2)
    return out, delta_sigma, mask


def test_load_reference_averages_frames(tmp_path):
    a = np.full((2, 3, 3, 4), 1.0, dtype=np.float32)
    b = np.full((2, 3, 3, 4), 3.0, dtype=np.float32)
    io.save_image(str(tmp_path / "a.npy"), a)
    io.save_image(str(tmp_path / "b.npy"), b)
    mean = reference.load_reference([str(tmp_path / "a.npy"), str(tmp_path / "b.npy")])
    assert np.allclose(mean, 2.0)
    assert np.allclose(reference.load_reference(str(tmp_path / "a.npy")), 1.0)


def test_detector_correction_recovers_offset_gain_and_efficiency():
    dark = np.broadcast_to(OFFSET, (6, 7, 3, 4)).copy()
    flat = frame(np.zeros((3, 3)))  # unpolarised at the camera
    linear_blank = frame(np.tile([np.cos(0.3), np.sin(0.3), 0.0], (3, 1)))

    corr = reference.compute_detector_correction(dark=dark, flat=flat, linear_blank=linear_blank)
    assert np.allclose(corr["offset"], OFFSET)
    assert np.allclose(corr["gain"], GAIN / GAIN.mean(axis=1, keepdims=True))
    assert np.allclose(corr["analyser_efficiency"], EFFICIENCY)
    assert np.allclose(corr["diagnostics"]["linear_blank_aolp_deg"], np.degrees(0.15))

    # A corrected arbitrary state reads back exactly.
    state = np.array([[0.3, -0.5, 0.0], [0.1, 0.2, 0.0], [-0.6, 0.4, 0.0]])
    corrected = reference.apply_detector_correction(frame(state), corr)
    s1 = (corrected[..., 0] - corrected[..., 2]) / (corrected[..., 0] + corrected[..., 2])
    s2 = (corrected[..., 1] - corrected[..., 3]) / (corrected[..., 0] + corrected[..., 2])
    assert np.allclose(s1[0, 0], state[:, 0])
    assert np.allclose(s2[0, 0], state[:, 1])


def test_measure_source_stokes_recovers_elliptical_source_and_handedness():
    dark = np.broadcast_to(OFFSET, (6, 7, 3, 4)).copy()
    flat = frame(np.zeros((3, 3)))
    linear_blank = frame(np.tile([1.0, 0.0, 0.0], (3, 1)))
    corr = reference.compute_detector_correction(dark=dark, flat=flat, linear_blank=linear_blank)

    for handedness in (1.0, -1.0):
        source = qwp_source(handedness=handedness)
        S, diag = reference.measure_source_stokes(frame(source), corr, nominal_S_i_hat=[0, 0, handedness])
        assert np.allclose(S, source, atol=1e-9)
        assert np.sign(diag["ellipticity_deg"][0]) == handedness

    # Linear nominal: renormalised to a unit linear state with S3 = 0.
    lin = np.tile([np.cos(0.4), np.sin(0.4), 0.0], (3, 1))
    S, _ = reference.measure_source_stokes(frame(lin), corr, nominal_S_i_hat=[1, 0, 0])
    assert np.allclose(S, lin, atol=1e-9)


def test_measure_source_stokes_uses_roi():
    corr = reference.compute_detector_correction(dark=np.broadcast_to(OFFSET, (6, 7, 3, 4)).copy())
    image = frame(np.zeros((3, 3)), shape=(6, 7))
    image[1:3, 2:5] = camera(qwp_source(), efficiency=np.ones(3))
    S, _ = reference.measure_source_stokes(
        image, {**corr, "gain": GAIN.tolist()}, nominal_S_i_hat=[0, 0, 1], roi=[2, 5, 1, 3]
    )
    assert np.allclose(S, qwp_source(), atol=1e-9)


def test_flat_with_wrong_shape_raises():
    with pytest.raises(ValueError, match="shape"):
        reference.compute_detector_correction(n_channels=3, flat=np.ones((4, 4, 2, 4)))


@pytest.mark.parametrize(
    "source",
    [
        qwp_source(),
        qwp_source(handedness=-1.0),
        np.tile([0.0, 0.0, 1.0], (3, 1)),
        np.tile([1.0, 0.0, 0.0], (3, 1)),
    ],
)
def test_invert_general_source_recovers_stress(source):
    rng = np.random.default_rng(3)
    n = 2000
    delta_sigma = rng.uniform(0, 5e4, n)
    theta = rng.uniform(-np.pi / 2, np.pi / 2, n)
    sxx = 0.5 * delta_sigma * np.cos(2 * theta)
    sxy = 0.5 * delta_sigma * np.sin(2 * theta)
    S = np.stack(
        [
            predict_stokes(sxx, -sxx, sxy, C_TRUE[c], 1.0, THICKNESS, WAVELENGTHS[c], source[c])
            for c in range(3)
        ],
        axis=1,
    )
    theta_fit, ds_fit = invert_general_source(S, source, WAVELENGTHS, C_TRUE, 1.0, THICKNESS, sigma_max=5e4)
    assert np.mean(np.abs(ds_fit - delta_sigma) < 10.0) > 0.99
    # Orientation is recovered modulo pi/2 for every pixel (and modulo pi unless the source is linear).
    err = np.abs((theta_fit - theta + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    ok = delta_sigma > 1e3
    assert np.mean(err[ok] < 1e-3) > 0.99


def test_source_stokes_per_channel_shapes():
    assert source_stokes_per_channel([1, 0], 3).shape == (3, 3)
    assert np.allclose(source_stokes_per_channel([[1, 0], [0, 1], [1, 0]], 3)[:, 2], 0.0)
    with pytest.raises(ValueError):
        source_stokes_per_channel(np.zeros((2, 3)), 3)


def test_end_to_end_measured_source_beats_raw_blank_flat_field():
    """Full chain: camera artefacts + elliptical source, corrected with the split references."""
    source = qwp_source()
    stokes, delta_sigma, mask = disk_stokes(source)
    raw = camera(stokes)
    dark = np.broadcast_to(OFFSET, raw.shape).copy()
    flat = np.broadcast_to(camera(np.zeros((3, 3))), raw.shape).copy()
    linear_blank = np.broadcast_to(camera(np.tile([1.0, 0, 0], (3, 1))), raw.shape).copy()
    blank_roi = [0, 6, 0, 6]  # stress-free corner

    corr = reference.compute_detector_correction(dark=dark, flat=flat, linear_blank=linear_blank)
    S_i, _ = reference.measure_source_stokes(raw, corr, nominal_S_i_hat=[0, 0, 1], roi=blank_roi)
    data = reference.apply_detector_correction(raw, corr)
    seed = phase_decomposed_seeding(data, WAVELENGTHS, C_TRUE, 1.0, THICKNESS, S_i_hat=S_i, sigma_max=4e4)
    good = np.abs(seed.delta_sigma - delta_sigma)[mask] < 0.02 * delta_sigma.max()
    assert good.mean() > 0.97

    # Legacy approach: polarised blank as flat field, nominal circular source.
    blank_med = np.median(raw[0:6, 0:6], axis=(0, 1))
    legacy = (raw - OFFSET) / (blank_med - OFFSET)
    seed_legacy = phase_decomposed_seeding(
        legacy, WAVELENGTHS, C_TRUE, 1.0, THICKNESS, S_i_hat=[0, 0, 1], sigma_max=4e4
    )
    legacy_good = np.abs(seed_legacy.delta_sigma - delta_sigma)[mask] < 0.02 * delta_sigma.max()
    assert good.mean() > legacy_good.mean() + 0.1


def test_calibration_with_measured_elliptical_source(tmp_path):
    source = qwp_source()
    size, radius = 34, 0.008
    ppm = 1800.0
    coords = (np.arange(size) - size / 2) / ppm
    X, Y = np.meshgrid(coords, -coords)
    disk = X**2 + Y**2 <= radius**2

    def save(name, arr):
        path = tmp_path / name
        io.save_image(str(path), arr.astype(np.float32))
        return str(path)

    steps = []
    for idx, load in enumerate([0.0, 2.0, 4.0, 6.0, 8.0]):
        sxx, syy, sxy = diametrical_stress_cartesian(X, Y, P=load, R=radius)
        stokes = np.zeros((size, size, 3, 3))
        for c in range(3):
            theta = 0.5 * np.arctan2(2 * sxy, sxx - syy)
            delta = (
                2 * np.pi * C_TRUE[c] * THICKNESS / WAVELENGTHS[c] * np.sqrt((sxx - syy) ** 2 + 4 * sxy**2)
            )
            stokes[:, :, c] = np.einsum("...ij,j->...i", mueller_matrix(theta, delta), np.r_[1.0, source[c]])[
                ..., 1:
            ]
        stokes[~disk] = source
        steps.append({"load": load, "image_file": save(f"load_{idx}.npy", camera(stokes))})

    shape = (size, size, 3, 4)
    config = {
        "method": "brazilian_disk",
        "wavelengths": WAVELENGTHS.tolist(),
        "thickness": THICKNESS,
        "geometry": {
            "radius_mm": radius * 1e3,
            "radius_px": radius * ppm,
            "center_px": [size / 2, size / 2],
            "edge_margin_fraction": 0.8,
            "contact_exclusion_fraction": 0.35,
        },
        "load_steps": steps,
        "dark_frame_file": [
            save("dark0.npy", np.broadcast_to(OFFSET, shape)),
            save("dark1.npy", np.broadcast_to(OFFSET, shape)),
        ],
        "flat_frame_file": save("flat.npy", np.broadcast_to(camera(np.zeros((3, 3))), shape)),
        "linear_blank_frame_file": save(
            "lin.npy", np.broadcast_to(camera(np.tile([1.0, 0, 0], (3, 1))), shape)
        ),
        "source_blank_frame_file": steps[0]["image_file"],
        "source_blank_roi": [0, 5, 0, 5],
        "fit": {"S_i_hat": [0.0, 0.0, 1.0], "initial_C": [2e-9, 2e-9, 2e-9], "max_points": 1500, "seed": 2},
        "output_profile": str(tmp_path / "profile.json"),
        "output_report": str(tmp_path / "report.md"),
        "output_diagnostics": str(tmp_path / "diag.npz"),
    }
    result = calibrate.run_calibration(config)
    profile = result["profile"]
    assert np.allclose(profile["S_i_hat"], source, atol=1e-6)
    assert profile["source_measurement"]["source"] == "measured"
    assert np.allclose(profile["C"], C_TRUE, rtol=1e-3)

    loaded = calibrate.load_calibration_profile(result["profile_file"])
    assert np.asarray(loaded["S_i_hat"]).shape == (3, 3)
    assert "detector_correction" in loaded

    # Same calibration using a separately characterised optics profile instead of raw references.
    optics_config = {key: config[key] for key in calibrate.OPTICS_REFERENCE_KEYS}
    optics_config.update(
        S_i_hat=[0, 0, 1], source_blank_roi=[0, 5, 0, 5], output_profile=str(tmp_path / "optics.json")
    )
    optics = calibrate.characterise_optics(optics_config)
    via_optics = {k: v for k, v in config.items() if k not in calibrate.OPTICS_REFERENCE_KEYS}
    via_optics.pop("source_blank_roi")
    via_optics["fit"] = {k: v for k, v in config["fit"].items() if k != "S_i_hat"}
    via_optics["optics_file"] = optics["profile_file"]
    via_optics["output_profile"] = str(tmp_path / "profile_optics.json")
    result2 = calibrate.run_calibration(via_optics)
    assert np.allclose(result2["profile"]["S_i_hat"], source, atol=1e-6)
    assert np.allclose(result2["profile"]["C"], C_TRUE, rtol=1e-3)


def test_legacy_blank_frame_file_key_is_rejected(tmp_path):
    config = {
        "wavelengths": [650, 550, 450],
        "thickness": 0.01,
        "geometry": {"radius_mm": 8, "radius_px": 10, "center_px": [5, 5]},
        "load_steps": [{"image_file": __file__, "load": 0.0}],
        "blank_frame_file": "blank.npy",
        "fit": {"S_i_hat": [0, 0, 1]},
    }
    with pytest.warns(UserWarning):
        with pytest.raises(ValueError, match="flat_frame_file"):
            calibrate.validate_calibration_config(config)


def _save(tmp_path, name, arr):
    path = tmp_path / name
    io.save_image(str(path), np.asarray(arr, dtype=np.float32))
    return str(path)


def _optics_config(tmp_path, shape=(8, 9, 3, 4)):
    return {
        "dark_frame_file": [_save(tmp_path, "d0.npy", np.broadcast_to(OFFSET, shape))] * 2,
        "flat_frame_file": _save(tmp_path, "flat.npy", np.broadcast_to(camera(np.zeros((3, 3))), shape)),
        "linear_blank_frame_file": _save(
            tmp_path, "lin.npy", np.broadcast_to(camera(np.tile([1.0, 0, 0], (3, 1))), shape)
        ),
        "source_blank_frame_file": _save(tmp_path, "src.npy", np.broadcast_to(camera(qwp_source()), shape)),
        "S_i_hat": [0, 0, 1],
        "output_profile": str(tmp_path / "optics" / "optics_profile.json"),
    }


def test_characterise_optics_writes_profile_report_and_checks(tmp_path):
    result = calibrate.characterise_optics(_optics_config(tmp_path))
    profile = calibrate.load_optics_profile(result["profile_file"])
    assert np.allclose(profile["S_i_hat"], qwp_source(), atol=1e-6)
    assert np.allclose(profile["detector_correction"]["analyser_efficiency"], EFFICIENCY)
    assert (tmp_path / "optics" / "optics_profile_report.md").exists()
    assert not [msg for level, msg in result["checks"] if level == "warn"]


def test_characterise_optics_flags_polarised_flat(tmp_path):
    config = _optics_config(tmp_path)
    # A "flat" that is partly polarised (e.g. by an oblique reflection).
    config["flat_frame_file"] = _save(
        tmp_path, "badflat.npy", np.broadcast_to(camera(np.tile([0.15, 0, 0], (3, 1))), (8, 9, 3, 4))
    )
    result = calibrate.characterise_optics(config)
    assert any(level == "warn" and "gain" in msg for level, msg in result["checks"])


def test_image_to_stress_uses_optics_file(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from photoelastimetry import main

    optics = calibrate.characterise_optics(_optics_config(tmp_path))
    raw = np.broadcast_to(camera(np.zeros((3, 3))), (8, 9, 3, 4))
    seeding = MagicMock(side_effect=RuntimeError("stop"))
    monkeypatch.setattr(main.photoelastimetry.seeding, "phase_decomposed_seeding", seeding)
    params = {
        "input_filename": _save(tmp_path, "input.npy", raw),
        "optics_file": optics["profile_file"],
        "C": C_TRUE.tolist(),
        "thickness": THICKNESS,
        "wavelengths": [650, 550, 450],
        "debug": False,
    }
    with pytest.raises(RuntimeError, match="stop"):
        main.image_to_stress(params)
    corrected = seeding.call_args.args[0]
    assert np.allclose(corrected[0, 0], corrected[0, 0, :, :1])  # gains removed
    assert np.allclose(seeding.call_args.kwargs["S_i_hat"], qwp_source(), atol=1e-6)

    # A per-experiment blank_roi re-measures the source, with handedness from the optics profile.
    params["blank_roi"] = [0, 4, 0, 4]
    params["source_blank"] = _optics_config(tmp_path)["source_blank_frame_file"]
    with pytest.raises(RuntimeError, match="stop"):
        main.image_to_stress(params)
    assert np.allclose(seeding.call_args.kwargs["S_i_hat"], qwp_source(), atol=1e-6)


def test_fresh_dark_keeps_stored_gain_and_efficiency():
    shape = (5, 6, 3, 4)
    stored = reference.compute_detector_correction(
        dark=np.broadcast_to(OFFSET, shape).copy(),
        flat=frame(np.zeros((3, 3)), shape[:2]),
        linear_blank=frame(np.tile([1.0, 0, 0], (3, 1)), shape[:2]),
    )
    new_offset = OFFSET + 3.0
    updated = reference.compute_detector_correction(
        dark=np.broadcast_to(new_offset, shape).copy(), base=stored
    )
    assert np.allclose(updated["offset"], new_offset)
    assert np.allclose(updated["gain"], stored["gain"])
    assert np.allclose(updated["analyser_efficiency"], stored["analyser_efficiency"])

    # Re-measuring the linear blank on top of a stored correction gives the same efficiency.
    again = reference.compute_detector_correction(
        linear_blank=frame(np.tile([1.0, 0, 0], (3, 1)), shape[:2]), base=stored
    )
    assert np.allclose(again["analyser_efficiency"], EFFICIENCY)


def test_channel_with_source_along_axis_is_ignored():
    """A channel whose linear source is parallel to the retarder axis carries no information."""
    source = np.array([[1.0, 0.0, 0.0], qwp_source()[1], qwp_source()[2]])
    delta_sigma = np.linspace(2e3, 4e4, 50)
    sxx = 0.5 * delta_sigma  # theta = 0: axis along x, parallel to channel 0's source
    S = np.stack(
        [
            predict_stokes(
                sxx, -sxx, np.zeros_like(sxx), C_TRUE[c], 1.0, THICKNESS, WAVELENGTHS[c], source[c]
            )
            for c in range(3)
        ],
        axis=1,
    )
    _, ds_fit = invert_general_source(S, source, WAVELENGTHS, C_TRUE, 1.0, THICKNESS, sigma_max=5e4)
    assert np.allclose(ds_fit, delta_sigma, rtol=1e-6)


@pytest.mark.parametrize(
    "source, expect_unwrap",
    [
        (np.tile([0.6, 0.0, 0.8], (3, 1)), False),  # elliptical: axis branch is physical
        (qwp_source(), False),
        (np.array([[1.0, 0.0, 0.0], [0.99, 0.141, 0.0], [0.98, 0.199, 0.0]]), True),  # purely linear
    ],
)
def test_quarter_turn_unwrapping_only_for_purely_linear_sources(monkeypatch, source, expect_unwrap):
    import photoelastimetry.seeding as seeding

    calls = []

    def spy(theta, quality=None):
        calls.append(theta)
        return theta

    monkeypatch.setattr(seeding, "unwrap_angles_graph_cut", spy)
    stokes, _, _ = disk_stokes(source, load=20.0, size=16)
    data = np.zeros(stokes.shape[:3] + (4,))
    data[..., 0], data[..., 2] = 0.5 * (1 + stokes[..., 0]), 0.5 * (1 - stokes[..., 0])
    data[..., 1], data[..., 3] = 0.5 * (1 + stokes[..., 1]), 0.5 * (1 - stokes[..., 1])
    seeding.phase_decomposed_seeding(data, WAVELENGTHS, C_TRUE, 1.0, THICKNESS, S_i_hat=source, sigma_max=4e4)
    assert bool(calls) == expect_unwrap


def test_characterise_optics_accepts_two_component_nominal(tmp_path):
    shape = (8, 9, 3, 4)
    lin = np.broadcast_to(camera(np.tile([1.0, 0, 0], (3, 1))), shape)
    config = {
        "dark_frame_file": _save(tmp_path, "d.npy", np.broadcast_to(OFFSET, shape)),
        "flat_frame_file": _save(tmp_path, "flat.npy", np.broadcast_to(camera(np.zeros((3, 3))), shape)),
        "linear_blank_frame_file": _save(tmp_path, "lin.npy", lin),
        "source_blank_frame_file": _save(tmp_path, "src.npy", lin),
        "S_i_hat": [1, 0],
        "output_profile": str(tmp_path / "optics.json"),
    }
    result = calibrate.characterise_optics(config)
    assert np.allclose(result["profile"]["S_i_hat"], np.tile([1.0, 0, 0], (3, 1)), atol=1e-9)
    assert any("Linear source DoLP" in msg for _, msg in result["checks"])

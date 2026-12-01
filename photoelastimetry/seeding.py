"""
Phase decomposed seeding for stress inversion.

This module implements the phase decomposed seeding method described in the paper
to provide resolved optical retardance and stress invariants for later recovery.
"""

import warnings
from dataclasses import dataclass

import numpy as np

from photoelastimetry.correction import compute_disorder_correction, estimate_grain_encounters
from photoelastimetry.image import compute_normalised_stokes, compute_stokes_components
from photoelastimetry.unwrapping import unwrap_angles_graph_cut


@dataclass
class PhaseDecomposedSeed:
    """Resolved seed state returned by :func:`phase_decomposed_seeding`."""

    retardance: np.ndarray
    theta: np.ndarray
    delta_sigma: np.ndarray

    def __post_init__(self):
        self.retardance = np.asarray(self.retardance, dtype=float)
        self.theta = np.asarray(self.theta, dtype=float)
        self.delta_sigma = np.asarray(self.delta_sigma, dtype=float)

        if self.retardance.ndim < 1:
            raise ValueError("retardance must have at least one dimension.")
        if self.retardance.shape[:-1] != self.theta.shape:
            raise ValueError(
                "retardance spatial shape must match theta shape; "
                f"got {self.retardance.shape[:-1]} and {self.theta.shape}."
            )
        if self.theta.shape != self.delta_sigma.shape:
            raise ValueError(
                "theta and delta_sigma must have matching shapes; "
                f"got {self.theta.shape} and {self.delta_sigma.shape}."
            )

    def to_stress_map(self, K=0.5):
        """Reconstruct a stress map using a principal-stress ratio assumption."""
        return principal_invariants_to_stress_map(self.delta_sigma, self.theta, K=K)


def _normalise_input_stokes_vector(S_i_hat):
    """Ensure the incoming Stokes vector uses the internal 3-component representation."""
    S_i_hat = np.asarray(S_i_hat, dtype=float)
    if S_i_hat.shape == (2,):
        S_i_hat = np.append(S_i_hat, 0.0)
    if S_i_hat.shape != (3,):
        raise ValueError(f"S_i_hat must have shape (2,) or (3,), got {S_i_hat.shape}")
    return S_i_hat


def source_stokes_per_channel(S_i_hat, n_channels):
    """
    Return the incoming Stokes state as one ``[S1_hat, S2_hat, S3_hat]`` row per channel.

    Accepts a single state of length 2 or 3 (shared by every channel) or an array of
    shape ``(n_channels, 2)`` / ``(n_channels, 3)``. Two-component states get ``S3_hat = 0``.
    """
    S = np.asarray(S_i_hat, dtype=float)
    if S.ndim == 1:
        if S.size not in (2, 3):
            raise ValueError(f"S_i_hat must have length 2 or 3, got {S.size}.")
        S = np.broadcast_to(_normalise_input_stokes_vector(S), (n_channels, 3)).copy()
    elif S.ndim == 2 and S.shape[0] == n_channels and S.shape[1] in (2, 3):
        if S.shape[1] == 2:
            S = np.concatenate([S, np.zeros((n_channels, 1))], axis=1)
    else:
        raise ValueError(
            f"S_i_hat must have shape (2,), (3,), ({n_channels}, 2) or ({n_channels}, 3); got {S.shape}."
        )
    return S


def _is_ideal_shared_source(S_channels, tol=1e-9):
    """True when every channel shares one exactly linear or exactly circular source state."""
    if not np.allclose(S_channels, S_channels[0], atol=tol, rtol=0):
        return False
    s = S_channels[0]
    return abs(s[2]) <= tol or (abs(s[0]) <= tol and abs(s[1]) <= tol)


# Smallest perpendicular source component (relative to the retarder axis) for which a channel
# is treated as carrying retardance information.
_MIN_SOURCE_LEVER = 1e-6


def _general_retardance_candidates(s_lin, S_in, two_theta, n_max):
    """
    Candidate retardances for a linear retarder at fixed axis angle acting on any source state.

    A linear retarder rotates the Stokes vector by ``delta`` about the equatorial axis
    ``a = (cos 2theta, sin 2theta, 0)``. Projecting the measured linear Stokes components
    onto ``b = (-sin 2theta, cos 2theta)`` gives ``R cos(delta + phi) = b . s`` where
    ``(u, w) = (b . S_in, S3_in)``, ``R = |(u, w)|`` and ``phi = atan2(w, u)``.

    Parameters
    ----------
    s_lin : ndarray, shape (P, C, 2)
        Measured normalised linear Stokes components.
    S_in : ndarray, shape (C, 3) or (P, C, 3)
        Incoming Stokes state per channel.
    two_theta : ndarray, shape (P,)
        Twice the retarder axis angle.
    n_max : int
        Highest whole-wave order to include.

    Returns
    -------
    ndarray, shape (P, C, K)
        Candidate retardances (radians); NaN where negative, and all NaN for a channel whose
        source is parallel to the retarder axis (it carries no retardance information).
    """
    c2 = np.cos(two_theta)[:, np.newaxis]
    s2 = np.sin(two_theta)[:, np.newaxis]
    S_in = np.broadcast_to(S_in, s_lin.shape[:-1] + (3,))
    u = -s2 * S_in[..., 0] + c2 * S_in[..., 1]
    w = S_in[..., 2]
    R = np.hypot(u, w)
    phi = np.arctan2(w, u)
    m = -s2 * s_lin[..., 0] + c2 * s_lin[..., 1]
    # When the source lies along the retarder axis (R -> 0) the channel carries no retardance
    # information: return no candidates rather than inventing beta = pi/2 ones.
    informative = R > _MIN_SOURCE_LEVER
    beta = np.arccos(np.clip(np.divide(m, R, out=np.zeros_like(m), where=informative), -1.0, 1.0))

    orders = 2 * np.pi * np.arange(-1, n_max + 2)
    cands = np.concatenate(
        [
            (-phi + beta)[..., np.newaxis] + orders,
            (-phi - beta)[..., np.newaxis] + orders,
        ],
        axis=-1,
    )
    cands = np.where(informative[..., np.newaxis], cands, np.nan)
    return np.where(cands >= -1e-9, np.maximum(cands, 0.0), np.nan)


def invert_general_source(S_m_hat, S_i_hat, wavelengths, C_values, nu, L, sigma_max=None, n_max=6):
    """
    Recover principal-stress orientation and difference for any (elliptical) source state.

    Unlike :func:`invert_wrapped_retardance`, which assumes an exactly linear or exactly
    circular source shared by all channels, this accepts a separate, generally elliptical
    source per channel (e.g. a quarter-wave plate that is only quarter-wave at one
    wavelength), as measured from a polarised blank.

    The retarder axis is the direction perpendicular to the change in linear Stokes
    components ``s - S_in`` (the component along the axis is conserved), averaged across
    channels as an axial quantity. Both axis branches (theta and theta + pi/2, which
    flip the sign of the rotation) are tested, and the per-channel retardance candidates
    that agree best on a single principal-stress difference are selected.

    Parameters
    ----------
    S_m_hat : ndarray, shape (..., C, 2)
        Measured normalised Stokes components.
    S_i_hat : array-like
        Incoming state, shape (3,), (C, 3), or per-pixel (..., C, 3).
    wavelengths, C_values : ndarray, shape (C,)
        Wavelengths (m) and stress-optic coefficients (1/Pa).
    nu, L : float
        Solid fraction and thickness (m).
    sigma_max : float, optional
        Candidates above ``1.5 * sigma_max`` are rejected.
    n_max : int
        Highest whole-wave order searched.

    Returns
    -------
    theta : ndarray, shape (...)
        Principal-stress orientation in (-pi/2, pi/2].
    delta_sigma : ndarray, shape (...)
        Principal-stress difference (median of the per-channel estimates).
    """
    S_m_hat = np.asarray(S_m_hat, dtype=float)
    base_shape = S_m_hat.shape[:-2]
    n_channels = S_m_hat.shape[-2]
    s = S_m_hat.reshape(-1, n_channels, 2)
    P = s.shape[0]

    S_i = np.asarray(S_i_hat, dtype=float)
    if S_i.ndim <= 2:
        S_in = source_stokes_per_channel(S_i, n_channels)
    else:
        S_in = S_i.reshape(-1, n_channels, S_i.shape[-1])
        if S_in.shape[-1] != 3 or S_in.shape[0] != P:
            raise ValueError(f"Per-pixel S_i_hat must have shape {base_shape + (n_channels, 3)}.")

    factor = np.asarray(wavelengths, dtype=float) / (2 * np.pi * np.asarray(C_values, dtype=float) * nu * L)

    d = s - S_in[..., :2]
    A = np.sum(d[..., 0] ** 2 - d[..., 1] ** 2, axis=-1)
    B = np.sum(2 * d[..., 0] * d[..., 1], axis=-1)
    # 0.5 * atan2(B, A) is the axial mean direction of d (mod pi); the axis is perpendicular to it.
    two_theta_0 = 0.5 * np.arctan2(B, A) + np.pi / 2

    best_metric = np.full(P, np.inf)
    best_sigma = np.zeros(P)
    best_two_theta = two_theta_0.copy()
    limit = None if sigma_max is None else 1.5 * sigma_max

    for branch in (0.0, np.pi):
        two_theta = two_theta_0 + branch
        cand = _general_retardance_candidates(s, S_in, two_theta, n_max) * factor[:, np.newaxis]
        # Channels with no candidates at all carry no information on this branch; they are left
        # out of the agreement test. (Decided before the sigma_max cut, which instead rules out
        # informative channels whose every candidate is too large.)
        informative = np.any(np.isfinite(cand), axis=-1)
        if limit is not None:
            cand = np.where(cand <= limit, cand, np.nan)
        filled = np.where(np.isnan(cand), np.inf, cand)
        K = cand.shape[-1]
        for anchor_c in range(n_channels):
            for k in range(K):
                target = cand[:, anchor_c, k]
                ok = np.isfinite(target)
                if not np.any(ok):
                    continue
                idx = np.argmin(np.abs(filled - target[:, np.newaxis, np.newaxis]), axis=-1)
                chosen = np.take_along_axis(filled, idx[..., np.newaxis], axis=-1)[..., 0]
                ok &= np.all(np.isfinite(chosen) | ~informative, axis=-1)
                used = np.where(ok[:, np.newaxis] & informative, chosen, np.nan)
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows are masked by ok
                    metric = np.where(ok, np.nanvar(used, axis=-1), np.inf)
                    median = np.nanmedian(used, axis=-1)
                better = metric < best_metric
                if np.any(better):
                    best_metric[better] = metric[better]
                    best_sigma[better] = median[better]
                    best_two_theta[better] = two_theta[better]

    theta = 0.5 * best_two_theta
    theta = (theta + np.pi / 2) % np.pi - np.pi / 2
    theta = np.where(theta <= -np.pi / 2, theta + np.pi, theta)
    return theta.reshape(base_shape), best_sigma.reshape(base_shape)


def _delta_sigma_to_retardance(delta_sigma, wavelengths, C_values, nu, L):
    """Convert principal-stress difference to resolved retardance per wavelength."""
    delta_sigma = np.asarray(delta_sigma, dtype=float)
    wavelengths = np.asarray(wavelengths, dtype=float)
    C_values = np.asarray(C_values, dtype=float)
    factor = (2 * np.pi * C_values * nu * L) / wavelengths
    return delta_sigma[..., np.newaxis] * factor


def retardance_to_delta_sigma(retardance, wavelengths, C_values, nu, L, reduction="median"):
    """
    Convert resolved retardance to principal-stress difference.

    Parameters
    ----------
    retardance : ndarray
        Resolved retardance with shape (..., n_wavelengths).
    wavelengths : ndarray
        Wavelengths in meters.
    C_values : ndarray
        Stress-optic coefficients.
    nu : float
        Solid fraction.
    L : float
        Thickness.
    reduction : {"median", "mean", "none"}
        Reduction across wavelengths. ``"none"`` returns one stress estimate per channel.

    Returns
    -------
    ndarray
        Principal-stress-difference estimate with shape ``retardance.shape[:-1]`` unless
        ``reduction="none"``, in which case the per-channel estimates are returned.
    """
    retardance = np.asarray(retardance, dtype=float)
    wavelengths = np.asarray(wavelengths, dtype=float)
    C_values = np.asarray(C_values, dtype=float)

    if wavelengths.shape != C_values.shape:
        raise ValueError(
            f"wavelengths and C_values must have matching shapes, got {wavelengths.shape} and {C_values.shape}"
        )
    if retardance.shape[-1] != wavelengths.shape[0]:
        raise ValueError(
            f"retardance last axis must have length {wavelengths.shape[0]}, got {retardance.shape[-1]}"
        )

    factor = wavelengths / (2 * np.pi * C_values * nu * L)
    delta_sigma = retardance * factor

    if reduction == "median":
        return np.nanmedian(delta_sigma, axis=-1)
    if reduction == "mean":
        return np.nanmean(delta_sigma, axis=-1)
    if reduction == "none":
        return delta_sigma
    raise ValueError(f"Unsupported reduction '{reduction}'. Use 'median', 'mean', or 'none'.")


def invert_wrapped_retardance(S_m_hat, S_i_hat):
    """
    Invert measured Stokes parameters to get wrapped retardance and orientation.

    Parameters
    ----------
    S_m_hat : ndarray
        Measured normalised Stokes parameters [S1, S2] for each channel.
        Shape: (..., n_wavelengths, 2)
    S_i_hat : ndarray
        Input normalised Stokes parameter [S1, S2, S3].

    Returns
    -------
    theta : float
        Principal stress orientation in radians [0, pi/2].
    delta_wrap : ndarray
        Wrapped retardance [0, pi] for each channel. Shape: (..., n_wavelengths)
    """

    s1 = S_m_hat[..., 0]
    s2 = S_m_hat[..., 1]

    # Check for circular polarization input (large S3 component)
    is_circular = abs(S_i_hat[2]) > 0.9

    if is_circular:
        # Circular polarisation implementation
        # Reference: "Advancing instantaneous photoelastic method with color polarization camera", Zhang et al.

        S3_in = S_i_hat[2]

        # Calculate theta
        # General case for S3_in (can be +1 or -1)
        # S1 = S3_in * sin(2theta) * sin(delta)
        # S2 = -S3_in * cos(2theta) * sin(delta)
        #
        # We want to recover 2theta.
        # S1 = -S3_in * sin(2theta) * sin(delta)
        # S2 = S3_in * cos(2theta) * sin(delta)
        #
        # sin(2theta) ~ -S1 / S3_in
        # cos(2theta) ~ S2 / S3_in
        # 2theta = atan2(-S1/S3_in, S2/S3_in) = atan2(-S1*S3_in, S2*S3_in)

        # Sum vectors over wavelengths for robustness
        # Note: arctan2(y, x). y ~ sin(2theta), x ~ cos(2theta)
        # S1 ~ sin(2theta), S2 ~ -cos(2theta)
        # => x (cos) ~ -S2, y (sin) ~ S1

        x_sum = np.sum(-s2 * S3_in, axis=-1)
        y_sum = np.sum(s1 * S3_in, axis=-1)
        theta = 0.5 * np.arctan2(y_sum, x_sum)

        # Calculate delta (wrapped)
        # Magnitude = |sin(delta)| => delta_wrap in [0, pi/2]
        magnitude = np.sqrt(s1**2 + s2**2)
        magnitude = np.clip(magnitude, 0, 1)
        delta_wrap = np.arcsin(magnitude)

        return theta, delta_wrap

    S1_in = S_i_hat[0]
    S2_in = S_i_hat[1]

    # Calculate alpha (input polarisation angle) from Stokes parameters
    alpha = 0.5 * np.arctan2(S2_in, S1_in)

    # Calculate difference vector components
    dx = s2 - S2_in
    dy = S1_in - s1

    # Sum vectors over wavelengths to handle wrap-around and weight by signal strength
    x_sum = np.sum(dx, axis=-1)
    y_sum = np.sum(dy, axis=-1)

    # 2*theta = atan2(Y, X)
    theta_mean = 0.5 * np.arctan2(y_sum, x_sum)
    sin_weight = np.abs(np.sin(2 * (theta_mean - alpha)))
    R = np.sqrt(dx**2 + dy**2)
    raw_magnitude = R / 2.0

    # Avoid division by zero at isoclinics (where W -> 0)
    sin_weight_expanded = sin_weight[..., np.newaxis]

    # Use where to handle safe division
    sin_sq_delta_2 = np.divide(raw_magnitude, sin_weight_expanded, where=(sin_weight_expanded > 1e-3))

    # If too close to isoclinic, fallback or set to 0
    sin_sq_delta_2 = np.where(sin_weight_expanded <= 1e-3, 0.0, sin_sq_delta_2)

    # Clamp to [0, 1] for numerical stability
    sin_sq_delta_2 = np.clip(sin_sq_delta_2, 0, 1)

    delta_wrap = 2 * np.arcsin(np.sqrt(sin_sq_delta_2))

    # theta = 0.5 * np.arctan2(
    #     y_sum * np.mean(np.sin(delta_wrap), axis=-1), x_sum * np.mean(np.sin(delta_wrap), axis=-1)
    # )
    theta = theta_mean  # Using mean theta directly

    return theta, delta_wrap


def resolve_fringe_orders(
    delta_wrap, wavelengths, C_values, nu, L, sigma_max=None, n_max=6, is_circular=False
):
    """
    Resolve fringe orders using multi-wavelength consistency.

    Parameters
    ----------
    delta_wrap : ndarray
        Wrapped retardance for each wavelength. Shape (..., n_wavelengths)
    wavelengths : ndarray
        Wavelengths in meters.
    C_values : ndarray
        Stress-optic coefficients.
    nu : float
        Solid fraction.
    L : float
        Thickness.
    sigma_max : float, optional
        Maximum expected stress difference (Pa).
    n_max : int
        Maximum fringe order to search.
    is_circular : bool, optional
        Whether the input data is from a circular polariscope (affects wrapping strategies).

    Returns
    -------
    delta_sigma : float or ndarray
        Estimated stress difference.
    """
    # Ensure inputs are arrays
    delta_wrap = np.asarray(delta_wrap)
    wavelengths = np.asarray(wavelengths)
    C_values = np.asarray(C_values)

    n_channels = wavelengths.shape[0]
    base_shape = delta_wrap.shape[:-1]

    # Flatten pixel dimensions for vectorized processing
    if len(base_shape) > 0:
        n_pixels = np.prod(base_shape)
        d_wrap_flat = delta_wrap.reshape(n_pixels, n_channels)
    else:
        n_pixels = 1
        d_wrap_flat = delta_wrap.reshape(1, n_channels)

    # Calculate factor for delta -> sigma conversion
    factor = wavelengths / (2 * np.pi * C_values * nu * L)

    # Pre-generate search strategies for one channel
    channel_strategies_indices = []
    candidate_stresses = []

    # Pre-calculate all possible stress candidates for each channel
    # This avoids recomputing them N^2 times in the inner loop
    for c in range(n_channels):
        strategies = []
        if is_circular:
            # Circular: k*pi +/- delta
            for k in range(n_max):
                strategies.append((np.pi * k, 1.0))
                if k > 0:
                    strategies.append((np.pi * k, -1.0))
        else:
            # Linear: 2*pi*n +/- delta
            n_vals = np.arange(n_max + 1)
            for n in n_vals:
                strategies.append((2 * np.pi * n, 1.0))
                for n in n_vals:
                    strategies.append((2 * np.pi * (n + 1), -1.0))

        # Remove duplicates if any (though construction avoids them mostly)
        # Calculate candidates for this channel
        # Shape: (n_strategies, n_pixels)
        c_candidates = []
        effective_strategies = []

        for idx, (shift, sign) in enumerate(strategies):
            s = factor[c] * (shift + sign * d_wrap_flat[:, c])
            c_candidates.append(s)
            effective_strategies.append(idx)

        candidate_stresses.append(np.array(c_candidates))
        channel_strategies_indices.append(range(len(effective_strategies)))

    import itertools

    best_metric = np.full(n_pixels, np.inf)
    best_indices = np.zeros((n_pixels, n_channels), dtype=int)

    # Convert to list of arrays for faster indexing
    candidates_arrays = candidate_stresses  # List of (N_strat, N_pixels)

    # Iterate over all combinations of strategy INDICES
    for combo_indices in itertools.product(*channel_strategies_indices):
        # combo_indices is tuple (i, j, k)

        # Retrieve precomputed stresses (no compute here, just lookup)
        # s0, s1, s2...
        current_stresses_list = [candidates_arrays[c][idx] for c, idx in enumerate(combo_indices)]

        # Stack to (n_channels, n_pixels) -> Transpose to (n_pixels, n_channels)
        # Actually keeping as list of arrays is fine for math

        # Check sigma_max constraint
        if sigma_max is not None:
            # Efficient check: all must be < limit
            # AND all must be > 0 (stress difference is positive)
            limit = sigma_max * 1.5
            is_valid = True
            for s in current_stresses_list:
                # We can check validity per pixel
                # But to save doing math on invalid pixels, we compute a mask
                pass

            # Perform validity check vectorized
            # Stack for vectorized operations: shape (n_channels, n_pixels)
            # This stack is fast enough?
            stresses_stack = np.stack(current_stresses_list, axis=0)  # (Channels, Pixels)

            valid_mask = np.all((stresses_stack < limit) & (stresses_stack > -1e-10), axis=0)

            if not np.any(valid_mask):
                continue

            # Only compute metric for valid pixels
            # Metric: Sum of Squared Differences (proportional to variance)
            # SSD = sum((x - mean)^2)
            # For 3 values: (a-b)^2 + (b-c)^2 + (c-a)^2 is proportional to variance

            # Using vectorized variance is fine if masked
            # var(axis=0) on stack

            stresses_valid = stresses_stack[:, valid_mask]
            metric = np.var(stresses_valid, axis=0)

            # Compare with best
            current_best_valid = best_metric[valid_mask]
            improvement_mask = metric < current_best_valid

            # Where we have valid pixels that improve on the metric:
            # We need to map back to original indices
            # valid_mask is size n_pixels (boolean)
            # improvement_mask is size count_nonzero(valid_mask)

            # Indices in the compressed array
            # We want indices in the full array where (valid & improvement)

            # Full boolean mask
            update_mask = np.zeros(n_pixels, dtype=bool)
            update_mask[valid_mask] = improvement_mask

            if np.any(update_mask):
                best_metric[update_mask] = metric[improvement_mask]
                best_indices[update_mask] = combo_indices

        else:
            # Similar logic without bounds check
            stresses_stack = np.stack(current_stresses_list, axis=0)
            metric = np.var(stresses_stack, axis=0)
            update_mask = metric < best_metric
            best_metric[update_mask] = metric[update_mask]
            best_indices[update_mask] = combo_indices

    # Reconstruct best comparison
    # best_indices shape (n_pixels, n_channels)
    final_stresses = np.zeros((n_pixels, n_channels))
    for c in range(n_channels):
        # Advanced indexing: valid strategy index per pixel
        strat_indices = best_indices[:, c]
        # candidate_stresses[c] has shape (N_strat, n_pixels)
        # We need to pick element [strat_indices[p], p] for each pixel p
        # Row indices: strat_indices
        # Col indices: arange(n_pixels)
        final_stresses[:, c] = candidates_arrays[c][strat_indices, np.arange(n_pixels)]

    # Final median
    best_delta_sigma = np.median(final_stresses, axis=1)

    # Reshape back to original shape
    if len(base_shape) > 0:
        return best_delta_sigma.reshape(base_shape)
    else:
        return best_delta_sigma.item()


def principal_invariants_to_stress_map(delta_sigma, theta, K=1):
    """
    Convert principal-stress invariants to a stress map using ratio ``K``.

    Under these conditions, the stresses are:
     - sigma_1 = delta_sigma / (1 - K)
     - sigma_2 = K * sigma_1
     - p = (sigma_1 + sigma_2) / 2
     - sigma_xx = p + (delta_sigma / 2) * cos(2*theta)
     - sigma_yy = p - (delta_sigma / 2) * cos(2*theta)
     - sigma_xy = (delta_sigma / 2) * sin(2*theta)

    Parameters
    ----------
    delta_sigma : float
        Stress difference.
    theta : float
        Orientation.

    Returns
    -------
    stress_map : ndarray
        Stress components [sigma_xx, sigma_yy, sigma_xy] with shape (..., 3).
    """
    delta_sigma = np.asarray(delta_sigma, dtype=float)
    theta = np.asarray(theta, dtype=float)
    sigma_1 = delta_sigma / (1 - K)
    sigma_2 = K * sigma_1
    p = (sigma_1 + sigma_2) / 2
    cos_2theta = np.cos(2 * theta)
    sin_2theta = np.sin(2 * theta)
    sigma_xx = p + (delta_sigma / 2) * cos_2theta
    sigma_yy = p - (delta_sigma / 2) * cos_2theta
    sigma_xy = (delta_sigma / 2) * sin_2theta

    return np.stack([sigma_xx, sigma_yy, sigma_xy], axis=-1)


def phase_decomposed_seeding(
    data,
    wavelengths,
    C_values,
    nu,
    L,
    S_i_hat=None,
    sigma_max=None,
    n_max=6,
    correction_params=None,
    debug=False,
):
    """
    Compute a resolved optical seed using the phase decomposed seeding method.

    Parameters
    ----------
    data : ndarray
        Input image data.
    wavelengths : ndarray
        Wavelengths in meters.
    C_values : ndarray
        Stress-optic coefficients.
    nu : float
        Solid fraction.
    L : float
        Sample thickness in meters.
    S_i_hat : ndarray, optional
        Incoming normalised Stokes vector.
    sigma_max : float, optional
        Maximum allowed stress difference (Pa).
    n_max : int
        Maximum fringe order to search.
    correction_params : dict, optional
        Parameters for disorder correction:
        - enabled (bool): whether to apply correction
        - order_param (float): order parameter |m| [0, 1]
        - N (float, optional): number of encounters
        - d (float, optional): particle diameter (to calculate N)
    debug : bool
        Whether to print debug information.

    Returns
    -------
    PhaseDecomposedSeed
        Resolved retardance and principal-stress invariants for later recovery.
    """
    # Flatten data for processing
    H, W = data.shape[:2]

    # Compute normalised Stokes for all pixels
    # Function signature: compute_normalised_stokes(data, S_i_hat) -> S_m_hat (H, W, n_wl, 2)
    # Note: image.compute_normalised_stokes expects specific data format.
    # Assuming standard format (H, W, n_wl, n_angles)

    I_0 = data[..., 0]
    I_45 = data[..., 1]
    I_90 = data[..., 2]
    I_135 = data[..., 3]

    S0, S1, S2 = compute_stokes_components(I_0, I_45, I_90, I_135)
    S1_hat, S2_hat = compute_normalised_stokes(S0, S1, S2)
    S_m_hat = np.stack([S1_hat, S2_hat], axis=-1)

    # Reshape for vectorized processing
    S_flat = S_m_hat.reshape(-1, S_m_hat.shape[-2], S_m_hat.shape[-1])

    if S_i_hat is None:
        # Default: linear horizontal polarization
        S_i_hat = np.array([1.0, 0.0, 0.0])

    n_channels = S_m_hat.shape[-2]
    S_channels = source_stokes_per_channel(S_i_hat, n_channels)
    if not _is_ideal_shared_source(S_channels):
        # Measured (generally elliptical, per-channel) source: use the general inversion.
        theta, delta_sigma = invert_general_source(
            S_m_hat, S_channels, wavelengths, C_values, nu, L, sigma_max=sigma_max, n_max=n_max
        )
        if np.all(np.abs(S_channels[:, 2]) <= 1e-9):
            # Purely linear sources cannot distinguish theta from theta + pi/2. Any S3 != 0 makes
            # the two axis branches physically different and the inversion has already chosen.
            theta = unwrap_angles_graph_cut(theta, quality=delta_sigma)
        return _finish_seed(delta_sigma, theta, wavelengths, C_values, nu, L, correction_params)

    S_i_hat = S_channels[0]

    # Vectorized inversion
    theta, delta_wrap = invert_wrapped_retardance(S_flat, S_i_hat)

    is_circular = abs(S_i_hat[2]) > 0.9

    # Vectorized fringe resolution
    delta_sigma = resolve_fringe_orders(
        delta_wrap, wavelengths, C_values, nu, L, sigma_max, n_max, is_circular=is_circular
    )

    # Unflatten theta and delta_sigma
    theta = theta.reshape(H, W)
    delta_sigma = delta_sigma.reshape(H, W)

    if debug:
        delta_wrap_RGB = delta_wrap.reshape(H, W, 3)
        delta_R = np.zeros_like(delta_sigma)
        delta_R = (delta_sigma * 2 * np.pi * C_values[0] * nu * L) / wavelengths[0]
        import matplotlib.pyplot as plt

        plt.figure(figsize=(15, 5))
        plt.subplot(1, 3, 1)
        plt.title("Wrapped Retardance (delta_wrap, R channel)")
        plt.imshow(delta_wrap_RGB[..., 0], cmap="inferno")
        plt.colorbar()
        plt.subplot(1, 3, 2)
        plt.title("Resolved Retardance (delta_sigma/C_eff)) for R channel")
        plt.imshow(delta_R, cmap="inferno")
        plt.colorbar()
        plt.subplot(1, 3, 3)
        plt.title("Principal Stress Orientation (theta)")
        plt.imshow(theta, cmap="hsv")
        plt.colorbar()
        plt.show()

    if is_circular:
        # Re-calculate theta robustly using the resolved stress difference
        # This handles the sign ambiguity of sin(delta) for each wavelength

        # Compute theoretical delta for all pixels and wavelengths
        # delta_sigma: (H, W) -> (H, W, 1) to broadcast vs (3,)
        delta_expected = (2 * np.pi * C_values * nu * L * delta_sigma[..., np.newaxis]) / wavelengths

        # Determine sign of sin(delta)
        sign_sin_delta = np.sign(np.sin(delta_expected))

        # Retrieve Stokes components (H, W, n_wl)
        s1 = S_m_hat[..., 0]
        s2 = S_m_hat[..., 1]
        S3_in = S_i_hat[2]

        # Weighted vector sum for 2*theta
        # Based on Mueller matrix in image.py:
        # S1 = S3 * sin(2theta) * sin(delta)
        # S2 = -S3 * cos(2theta) * sin(delta)
        #
        # sin(2theta) = S1 / (S3 * sin(delta)) ~ S1 * S3 * sgn(sin(delta))
        # cos(2theta) = -S2 / (S3 * sin(delta)) ~ -S2 * S3 * sgn(sin(delta))

        X = -s2 * S3_in * sign_sin_delta
        Y = s1 * S3_in * sign_sin_delta

        X_sum = np.sum(X, axis=-1)
        Y_sum = np.sum(Y, axis=-1)

        # 2*theta = atan2(Y, X)
        theta = 0.5 * np.arctan2(Y_sum, X_sum)

        # For stress tensor initialization (uses 2*theta), unwrapping is not strictly needed.
        unwrapped_theta = theta
    else:
        unwrapped_theta = unwrap_angles_graph_cut(theta, quality=delta_sigma)

    if correction_params and correction_params.get("unwrap_angles", False):
        unwrapped_theta = unwrap_angles_graph_cut(theta, quality=delta_sigma)

    return _finish_seed(delta_sigma, unwrapped_theta, wavelengths, C_values, nu, L, correction_params)


def _finish_seed(delta_sigma, unwrapped_theta, wavelengths, C_values, nu, L, correction_params):
    """Apply optional disorder correction and package the seed."""
    # Apply disorder correction if enabled
    if correction_params and correction_params.get("enabled", False):
        order_param = correction_params.get("order_param")

        N = correction_params.get("N")

        if N is None and "d" in correction_params:
            d = correction_params["d"]
            N = estimate_grain_encounters(nu, L, d)

        if N is not None:
            correction_factor = compute_disorder_correction(N, order_param)
            delta_sigma *= correction_factor

    retardance = _delta_sigma_to_retardance(delta_sigma, wavelengths, C_values, nu, L)

    return PhaseDecomposedSeed(retardance=retardance, theta=unwrapped_theta, delta_sigma=delta_sigma)

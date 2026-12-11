"""
Causal Onboard Feature Extractor for Project AETHER UWB NLOS Mitigation.
Used identically during offline dataset generation and live 50 Hz ROS 2 inference
to guarantee zero train-serve skew and zero ground-truth data leakage.
"""

import numpy as np
from aether_geometry import weighted_gauss_newton_3d

TABULAR_FEATURE_NAMES = [
    "raw_range_m",
    "prior_pred_range_m",
    "innovation_m",
    "abs_innovation_m",
    "loo_residual_m",
    "median_inno_diff_m",
    "range_rate_mps",
    "range_accel_mps2",
    "win_inno_mean_m",
    "win_inno_std_m",
    "win_inno_max_m",
    "anchor_z_m",
    "est_elev_angle_deg",
    "fp_power_drop_db",
]

SEQUENCE_FEATURE_NAMES = [
    "innovation_m",
    "loo_residual_m",
    "median_inno_diff_m",
    "range_rate_mps",
    "est_elev_angle_deg",
    "fp_power_drop_db",
]


def compute_frame_features(
    anchors: np.ndarray,
    ranges_now: np.ndarray,
    range_history: np.ndarray,
    inno_history: np.ndarray,
    prior_pos: np.ndarray,
    fp_power_drop_db: np.ndarray,
    dt: float = 0.02,
) -> np.ndarray:
    """
    Compute the 14 causal tabular features for each anchor i in [0..M-1] at frame t.

    Args:
        anchors: (M, 3) known anchor coordinates in ENU.
        ranges_now: (M,) measured UWB ranges at frame t.
        range_history: (W, M) causal window of recent ranges ending at frame t.
        inno_history: (W, M) causal window of recent innovations ending at frame t.
        prior_pos: (3,) causal filtered position estimate from t-1 (NO ground truth).
        fp_power_drop_db: (M,) DWM3000 (RX_RSSI - FP_RSSI) diagnostic in dB.
        dt: sampling step in seconds (default 0.02s for 50 Hz).

    Returns:
        feats: (M, 14) float32 array aligned with TABULAR_FEATURE_NAMES.
    """
    m = len(anchors)
    diffs = prior_pos[None, :] - anchors
    prior_ranges = np.linalg.norm(diffs, axis=1)
    prior_ranges_safe = np.maximum(prior_ranges, 1e-3)

    innovations = ranges_now - prior_ranges
    abs_inno = np.abs(innovations)
    med_inno = float(np.median(innovations))
    med_inno_diff = innovations - med_inno

    # Leave-One-Out (LOO) geometric consensus residual for each anchor i
    loo_res = np.zeros(m, dtype=np.float64)
    if m >= 5:
        for i in range(m):
            mask = np.ones(m, dtype=bool)
            mask[i] = False
            p_loo = weighted_gauss_newton_3d(
                anchors[mask], ranges_now[mask], init_pos=prior_pos, n_iters=2
            )
            if p_loo is not None and np.linalg.norm(p_loo - prior_pos) < 4.0:
                pred_i = float(np.linalg.norm(p_loo - anchors[i]))
                loo_res[i] = float(np.clip(ranges_now[i] - pred_i, -3.0, 3.0))
            else:
                loo_res[i] = float(np.clip(innovations[i], -3.0, 3.0))
    else:
        loo_res = np.clip(innovations, -3.0, 3.0)

    # First & second temporal derivatives from causal range window
    if len(range_history) >= 2:
        range_rate = (range_history[-1] - range_history[-2]) / dt
    else:
        range_rate = np.zeros(m, dtype=np.float64)

    if len(range_history) >= 3:
        range_accel = (range_history[-1] - 2.0 * range_history[-2] + range_history[-3]) / (dt * dt)
    else:
        range_accel = np.zeros(m, dtype=np.float64)

    # Rolling temporal statistics on innovation window
    win_mean = np.mean(inno_history, axis=0)
    win_std = np.std(inno_history, axis=0)
    win_max = np.max(inno_history, axis=0)

    # Geometric features (anchor elevation & grazing angle)
    anchor_z = anchors[:, 2]
    sin_elev = np.clip((anchor_z - prior_pos[2]) / prior_ranges_safe, -1.0, 1.0)
    elev_deg = np.degrees(np.arcsin(sin_elev))

    feats = np.column_stack([
        ranges_now,
        prior_ranges,
        innovations,
        abs_inno,
        loo_res,
        med_inno_diff,
        np.clip(range_rate, -15.0, 15.0),
        np.clip(range_accel, -250.0, 250.0),
        win_mean,
        win_std,
        win_max,
        anchor_z,
        elev_deg,
        fp_power_drop_db,
    ]).astype(np.float32)

    return feats

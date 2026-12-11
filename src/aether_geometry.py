"""
Core UWB Anchor Geometry & Deterministic Baseline Solver for Project AETHER.
Single source of truth matching ~/ros2_ws/uwb_sim.py (30x60 ft lab, 7x7x2.5 m arena).
"""

import numpy as np

# 8 Calibrated UWB Anchors in Gazebo World ENU Frame (meters)
# Alternating 3D opposing-tetrahedra heights eliminate vertical rank degeneracy (VDOP < 1.7)
ANCHORS_ENU = np.array([
    [-3.80, -3.80, 2.30],  # A1: SW Corner (High)
    [ 3.80, -3.80, 0.50],  # A2: SE Corner (Low)
    [-3.80,  3.80, 0.50],  # A3: NW Corner (Low)
    [ 3.80,  3.80, 2.30],  # A4: NE Corner (High)
    [-3.80,  0.00, 1.90],  # A5: W Mid-Edge (Mid-High)
    [ 3.80,  0.00, 0.80],  # A6: E Mid-Edge (Mid-Low)
    [ 0.00, -3.80, 1.90],  # A7: S Mid-Edge (Mid-High)
    [ 0.00,  3.80, 0.80],  # A8: N Mid-Edge (Mid-Low)
], dtype=np.float64)

ANCHOR_NAMES = [f"A{i+1}" for i in range(len(ANCHORS_ENU))]


def linear_least_squares_3d(anchors: np.ndarray, ranges: np.ndarray) -> np.ndarray | None:
    """
    Closed-form Linear Least Squares (LLS) 3D trilateration via anchor differencing.
    Requires at least 4 non-coplanar anchors.
    """
    if len(anchors) < 4 or len(ranges) < 4:
        return None
    A = 2.0 * (anchors[1:] - anchors[0])
    b = (ranges[0] ** 2 - ranges[1:] ** 2) + np.sum(anchors[1:] ** 2, axis=1) - np.sum(anchors[0] ** 2)
    try:
        p, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        return p
    except np.linalg.LinAlgError:
        return None


def weighted_gauss_newton_3d(
    anchors: np.ndarray,
    ranges: np.ndarray,
    weights: np.ndarray | None = None,
    init_pos: np.ndarray | None = None,
    n_iters: int = 3,
) -> np.ndarray | None:
    """
    Weighted non-linear Gauss-Newton multilateration refinement.
    When weights = 1 / sigma_i^2, this approximates the Maximum Likelihood Estimate (MLE).
    """
    if len(anchors) < 4 or len(ranges) < 4:
        return None

    p = linear_least_squares_3d(anchors, ranges) if init_pos is None else init_pos.copy()
    if p is None:
        return None

    if weights is None:
        w = np.ones(len(anchors), dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64), 1e-4, 1e4)

    sqrt_w = np.sqrt(w)

    for _ in range(n_iters):
        diffs = p - anchors
        dists = np.linalg.norm(diffs, axis=1, keepdims=True)
        if np.any(dists < 1e-3):
            break
        res = dists.flatten() - ranges
        J = diffs / dists

        # Apply row-wise square-root weights: solve min || diag(sqrt(w)) (J dp + res) ||^2
        J_w = J * sqrt_w[:, None]
        res_w = res * sqrt_w
        try:
            dp, _, _, _ = np.linalg.lstsq(J_w, -res_w, rcond=None)
            p = p + dp
            if np.linalg.norm(dp) < 1e-5:
                break
        except np.linalg.LinAlgError:
            break

    return p


def heuristic_solve_3d(
    anchors: np.ndarray,
    ranges: np.ndarray,
    prior_pos: np.ndarray | None = None,
    gate_threshold_m: float = 0.35,
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Baseline deterministic solver currently used in AETHER uwb_sim.py:
    Drops any anchor whose prior innovation exceeds `gate_threshold_m` (default 0.35 m).
    Returns (estimated_position, boolean_inlier_mask).
    """
    n = len(anchors)
    inlier_mask = np.ones(n, dtype=bool)
    if n < 4:
        return None, inlier_mask

    if prior_pos is not None and n > 4:
        innovations = np.abs(np.linalg.norm(anchors - prior_pos, axis=1) - ranges)
        cand_mask = innovations <= gate_threshold_m
        if np.sum(cand_mask) >= 4:
            inlier_mask = cand_mask

    p = weighted_gauss_newton_3d(anchors[inlier_mask], ranges[inlier_mask], n_iters=3)
    return p, inlier_mask

#!/usr/bin/env python3
"""
Step 1B: Physics-Grounded Multi-Trajectory UWB NLOS Dataset Generator & EDA
Generates strictly leakage-free Train / Validation / Unseen-Test datasets matching
Project AETHER's 7x7x2.5 m arena, 8 opposing-tetrahedra anchors, and IEEE 802.15.4z
multipath channel physics (LOS, Subtle Grazing NLOS, and Severe Blocked NLOS).
"""

import os
import sys
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from aether_geometry import ANCHORS_ENU, heuristic_solve_3d
from features import TABULAR_FEATURE_NAMES, SEQUENCE_FEATURE_NAMES, compute_frame_features

SEQ_LEN = 12  # 12 frames @ 20 Hz = 0.60s causal temporal context window
DT = 0.05     # 20 Hz effective UWB burst rate (fast training + rich dynamics)


def simulate_trajectory(traj_type: str, duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """
    Generate smooth 3D quadrotor ground-truth trajectories inside [-2.6, +2.6]^2 x [0.7, 2.3] m.
    Returns (T, 3) positions in ENU.
    """
    n_steps = int(duration_s / DT)
    t = np.arange(n_steps) * DT

    if traj_type == "hover":
        cx, cy, cz = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5), rng.uniform(1.2, 2.1)
        pos = np.column_stack([
            cx + 0.04 * np.sin(0.9 * t),
            cy + 0.04 * np.cos(0.8 * t),
            cz + 0.03 * np.sin(1.1 * t),
        ])
    elif traj_type == "circle":
        radius = rng.uniform(0.7, 1.6)
        cx, cy = rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)
        omega = rng.uniform(0.35, 0.65)
        phase = rng.uniform(0, 2 * np.pi)
        z0 = rng.uniform(1.4, 1.9)
        pos = np.column_stack([
            cx + radius * np.cos(omega * t + phase),
            cy + radius * np.sin(omega * t + phase),
            z0 + 0.20 * np.sin(omega * t),
        ])
    elif traj_type == "waypoint":
        # Smooth cubic spline interpolation between random indoor waypoints
        n_wp = max(4, int(duration_s / 4.0))
        wp_t = np.linspace(0, duration_s, n_wp)
        wps = np.column_stack([
            rng.uniform(-2.3, 2.3, size=n_wp),
            rng.uniform(-2.3, 2.3, size=n_wp),
            rng.uniform(0.9, 2.2, size=n_wp),
        ])
        from scipy.interpolate import CubicSpline
        cs = CubicSpline(wp_t, wps, bc_type="clamped")
        pos = cs(t)
    elif traj_type == "spiral":
        r0 = rng.uniform(0.4, 1.8)
        omega = rng.uniform(0.45, 0.75)
        r_t = 0.5 + 1.2 * (0.5 + 0.5 * np.sin(0.25 * t))
        pos = np.column_stack([
            r_t * np.cos(omega * t),
            r_t * np.sin(omega * t),
            1.45 + 0.45 * np.sin(0.35 * t),
        ])
    elif traj_type == "figure8":
        ax = rng.uniform(1.1, 1.9)
        ay = rng.uniform(1.1, 1.9)
        omega = rng.uniform(0.38, 0.55)
        pos = np.column_stack([
            ax * np.sin(omega * t),
            (ay / 2.0) * np.sin(2.0 * omega * t),
            1.75 + 0.25 * np.sin(omega * t),
        ])
    else:
        raise ValueError(f"Unknown trajectory type: {traj_type}")

    return pos.astype(np.float64)


def simulate_nlos_schedule(n_steps: int, pos_gt: np.ndarray, rng: np.random.Generator, stress_mode: bool = False):
    """
    Generate realistic indoor multipath corruption labels and biases across 8 anchors:
      Class 0 (Clean LOS)       : bias = 0.0 m,    sigma = 0.020 m
      Class 1 (Grazing NLOS)    : bias in [0.12, 0.34] m (invisible to 0.35m rule!)
      Class 2 (Blocked NLOS)    : bias in [0.38, 1.55] m (human/pillar blockage)
    """
    n_anc = len(ANCHORS_ENU)
    labels = np.zeros((n_steps, n_anc), dtype=np.int64)
    biases = np.zeros((n_steps, n_anc), dtype=np.float64)
    sigmas = np.full((n_steps, n_anc), 0.020, dtype=np.float64)
    fp_drop = rng.normal(2.5, 1.4, size=(n_steps, n_anc))  # Realistic LOS RSSI drop (dB)

    t_idx = 10
    while t_idx < n_steps - 10:
        # Low-elevation anchors (z < 1.0m) have higher physical occlusion likelihood
        elev_weights = np.where(ANCHORS_ENU[:, 2] < 1.2, 1.8, 0.8)
        elev_probs = elev_weights / np.sum(elev_weights)

        n_simultaneous = rng.choice([1, 2], p=[0.60, 0.40] if stress_mode else [0.80, 0.20])
        chosen_anchors = rng.choice(n_anc, size=n_simultaneous, replace=False, p=elev_probs)
        dur = int(rng.integers(18, 45))  # 0.9s to 2.25s occlusion episode
        end_idx = min(n_steps, t_idx + dur)

        for anc in chosen_anchors:
            # Mix of Class 1 (Subtle Grazing NLOS) and Class 2 (Severe Blocked NLOS)
            regime = int(rng.choice([1, 2], p=[0.52, 0.48]))
            if regime == 1:
                base_bias = rng.uniform(0.13, 0.33)
                extra_jitter = rng.normal(0.0, 0.030, size=end_idx - t_idx)
                labels[t_idx:end_idx, anc] = 1
                biases[t_idx:end_idx, anc] = np.clip(base_bias + extra_jitter, 0.10, 0.35)
                sigmas[t_idx:end_idx, anc] = 0.045
                fp_drop[t_idx:end_idx, anc] = rng.normal(5.6, 1.7, size=end_idx - t_idx)
            else:
                base_bias = rng.uniform(0.42, 1.48)
                extra_jitter = rng.normal(0.0, 0.065, size=end_idx - t_idx)
                labels[t_idx:end_idx, anc] = 2
                biases[t_idx:end_idx, anc] = np.clip(base_bias + extra_jitter, 0.36, 1.75)
                sigmas[t_idx:end_idx, anc] = 0.085
                fp_drop[t_idx:end_idx, anc] = rng.normal(10.8, 2.3, size=end_idx - t_idx)

        gap = int(rng.integers(8, 25) if stress_mode else rng.integers(15, 42))
        t_idx = end_idx + gap

    fp_drop = np.clip(fp_drop, 0.2, 22.0)
    return labels, biases, sigmas, fp_drop


def run_flight_episode(traj_type: str, duration_s: float, seed: int, stress_mode: bool = False):
    """
    Simulate one complete causal flight episode and extract ML features + ground-truth targets.
    """
    rng = np.random.default_rng(seed)
    pos_gt = simulate_trajectory(traj_type, duration_s, rng)
    n_steps = len(pos_gt)
    n_anc = len(ANCHORS_ENU)

    true_ranges = np.linalg.norm(ANCHORS_ENU[None, :, :] - pos_gt[:, None, :], axis=2)
    labels, biases, sigmas, fp_drop = simulate_nlos_schedule(n_steps, pos_gt, rng, stress_mode=stress_mode)
    noise = rng.normal(0.0, 1.0, size=(n_steps, n_anc)) * sigmas
    meas_ranges = np.maximum(0.05, true_ranges + biases + noise)

    # Causal state tracker (identical to onboard drone estimation: NO ground truth used!)
    est_pos = pos_gt[0].copy() + rng.normal(0, 0.02, size=3)
    inno_hist_all = np.zeros((n_steps, n_anc), dtype=np.float64)
    all_frame_feats = np.zeros((n_steps, n_anc, len(TABULAR_FEATURE_NAMES)), dtype=np.float32)

    # Also record heuristic baseline 3D errors per frame for direct benchmarking
    heuristic_pos_errs = np.zeros(n_steps, dtype=np.float32)

    seq_col_indices = [TABULAR_FEATURE_NAMES.index(name) for name in SEQUENCE_FEATURE_NAMES]

    for t in range(n_steps):
        prior_ranges = np.linalg.norm(ANCHORS_ENU - est_pos[None, :], axis=1)
        inno_hist_all[t] = meas_ranges[t] - prior_ranges

        w_start = max(0, t - 9)
        r_win = meas_ranges[w_start : t + 1]
        i_win = inno_hist_all[w_start : t + 1]

        feats_t = compute_frame_features(
            anchors=ANCHORS_ENU,
            ranges_now=meas_ranges[t],
            range_history=r_win,
            inno_history=i_win,
            prior_pos=est_pos,
            fp_power_drop_db=fp_drop[t],
            dt=DT,
        )
        all_frame_feats[t] = feats_t

        # Causal position update with baseline heuristic solver + EMA (no ground truth!)
        p_heur, _ = heuristic_solve_3d(ANCHORS_ENU, meas_ranges[t], prior_pos=est_pos, gate_threshold_m=0.35)
        if p_heur is not None and np.linalg.norm(p_heur - est_pos) < 3.0:
            est_pos = 0.45 * p_heur + 0.55 * est_pos
        heuristic_pos_errs[t] = float(np.linalg.norm(est_pos - pos_gt[t]))

    # Flatten valid frames (after initial SEQ_LEN warm-up) into ML samples
    X_tab_list, X_seq_list = [], []
    y_class_list, y_bias_list = [], []
    meta_list = []

    for t in range(SEQ_LEN, n_steps):
        for anc in range(n_anc):
            X_tab_list.append(all_frame_feats[t, anc])
            seq_slice = all_frame_feats[t - SEQ_LEN + 1 : t + 1, anc, :][:, seq_col_indices]
            X_seq_list.append(seq_slice)
            y_class_list.append(labels[t, anc])
            y_bias_list.append(float(biases[t, anc]))
            meta_list.append([
                t, anc, pos_gt[t, 0], pos_gt[t, 1], pos_gt[t, 2],
                true_ranges[t, anc], meas_ranges[t, anc], heuristic_pos_errs[t]
            ])

    return {
        "X_tab": np.array(X_tab_list, dtype=np.float32),
        "X_seq": np.array(X_seq_list, dtype=np.float32),
        "y_class": np.array(y_class_list, dtype=np.int64),
        "y_bias": np.array(y_bias_list, dtype=np.float32),
        "meta": np.array(meta_list, dtype=np.float32),
        "frames_pos_gt": pos_gt,
        "frames_meas_ranges": meas_ranges,
        "frames_labels": labels,
        "frames_biases": biases,
        "frames_fp_drop": fp_drop,
        "heuristic_pos_errs": heuristic_pos_errs,
    }


def merge_episodes(episodes: list[dict]) -> dict:
    return {
        "X_tab": np.concatenate([e["X_tab"] for e in episodes], axis=0),
        "X_seq": np.concatenate([e["X_seq"] for e in episodes], axis=0),
        "y_class": np.concatenate([e["y_class"] for e in episodes], axis=0),
        "y_bias": np.concatenate([e["y_bias"] for e in episodes], axis=0),
        "meta": np.concatenate([e["meta"] for e in episodes], axis=0),
    }


def generate_eda_plot(train_data: dict, test_data: dict, out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # 1. Class Distribution
    classes, counts = np.unique(train_data["y_class"], return_counts=True)
    class_labels = ["Clean LOS\n(Class 0)", "Grazing NLOS\n(Class 1)", "Blocked NLOS\n(Class 2)"]
    colors = ["#2ca02c", "#ff7f0e", "#d62728"]
    bars = axes[0].bar(class_labels, counts, color=colors, edgecolor="black", alpha=0.88)
    axes[0].set_title("Training Dataset Class Distribution")
    axes[0].set_ylabel("Anchor Range Samples")
    axes[0].grid(axis="y", alpha=0.35)
    for bar, cnt in zip(bars, counts):
        axes[0].text(bar.get_x() + bar.get_width() / 2, cnt + 150, f"{cnt}\n({100*cnt/sum(counts):.1f}%)",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, max(counts) * 1.18)

    # 2. Why Hard 0.35m Rule Fails on Class 1 (Kinematic Innovation Overlap)
    idx_inno = TABULAR_FEATURE_NAMES.index("innovation_m")
    for c, name, col in zip([0, 1, 2], ["Clean LOS", "Grazing NLOS", "Blocked NLOS"], colors):
        vals = train_data["X_tab"][train_data["y_class"] == c, idx_inno]
        axes[1].hist(vals, bins=45, range=(-0.25, 1.65), density=True, alpha=0.55, color=col, label=name)
    axes[1].axvline(0.35, color="black", linestyle="--", linewidth=1.8, label="Old Rule Gate (0.35m)")
    axes[1].set_title("Why Fixed Threshold (0.35m) Fails\non Subtle Grazing NLOS")
    axes[1].set_xlabel("Kinematic Innovation (m)")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    # 3. Leave-One-Out Geometric Residual vs True Bias (Regression Signal)
    idx_loo = TABULAR_FEATURE_NAMES.index("loo_residual_m")
    sample_idx = np.random.default_rng(7).choice(len(test_data["y_bias"]), size=1500, replace=False)
    for c, name, col in zip([0, 1, 2], ["Clean LOS", "Grazing NLOS", "Blocked NLOS"], colors):
        m = test_data["y_class"][sample_idx] == c
        axes[2].scatter(
            test_data["y_bias"][sample_idx][m],
            test_data["X_tab"][sample_idx][m, idx_loo],
            s=12, alpha=0.55, color=col, label=name
        )
    axes[2].plot([0, 1.6], [0, 1.6], "k--", lw=1.2, label="Ideal y = x")
    axes[2].set_title("Test Set Feature Signal:\nTrue NLOS Bias vs. LOO Residual")
    axes[2].set_xlabel("True NLOS Multipath Bias (m)")
    axes[2].set_ylabel("Leave-One-Out Residual (m)")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close()


def main():
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_dir = os.path.join(base_dir, "data")
    res_dir = os.path.join(base_dir, "results")
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    print("=== Step 1: Generating Strictly Trajectory-Split UWB ML Dataset ===")
    train_specs = [
        ("hover", 45.0, 101, False),
        ("circle", 55.0, 102, False),
        ("circle", 55.0, 103, True),
        ("waypoint", 60.0, 104, False),
        ("waypoint", 60.0, 105, True),
    ]
    val_specs = [
        ("spiral", 50.0, 201, False),
        ("spiral", 45.0, 202, True),
    ]
    test_specs = [
        ("figure8", 55.0, 301, False),
        ("figure8", 55.0, 302, True),
    ]

    train_eps = [run_flight_episode(*s) for s in train_specs]
    val_eps = [run_flight_episode(*s) for s in val_specs]
    test_eps = [run_flight_episode(*s) for s in test_specs]

    train_data = merge_episodes(train_eps)
    val_data = merge_episodes(val_eps)
    test_data = merge_episodes(test_eps)

    npz_path = os.path.join(data_dir, "uwb_dataset.npz")
    np.savez_compressed(
        npz_path,
        X_train=train_data["X_tab"], X_train_seq=train_data["X_seq"],
        y_train_cls=train_data["y_class"], y_train_bias=train_data["y_bias"],
        meta_train=train_data["meta"],
        X_val=val_data["X_tab"], X_val_seq=val_data["X_seq"],
        y_val_cls=val_data["y_class"], y_val_bias=val_data["y_bias"],
        meta_val=val_data["meta"],
        X_test=test_data["X_tab"], X_test_seq=test_data["X_seq"],
        y_test_cls=test_data["y_class"], y_test_bias=test_data["y_bias"],
        meta_test=test_data["meta"],
        feature_names=np.array(TABULAR_FEATURE_NAMES),
        seq_feature_names=np.array(SEQUENCE_FEATURE_NAMES),
    )

    # Save continuous test flight episodes for closed-loop localization benchmarking in Steps 4 & 5
    np.savez_compressed(
        os.path.join(data_dir, "unseen_figure8_stress_flight.npz"),
        pos_gt=test_eps[1]["frames_pos_gt"],
        meas_ranges=test_eps[1]["frames_meas_ranges"],
        labels=test_eps[1]["frames_labels"],
        biases=test_eps[1]["frames_biases"],
        fp_drop=test_eps[1]["frames_fp_drop"],
        heuristic_pos_errs=test_eps[1]["heuristic_pos_errs"],
    )

    # Export a clean human-readable CSV preview (first 500 rows) for course inspection
    csv_preview = os.path.join(data_dir, "dataset_preview_500rows.csv")
    with open(csv_preview, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(TABULAR_FEATURE_NAMES + ["label_class", "nlos_bias_m"])
        for i in range(min(500, len(train_data["X_tab"]))):
            row = [f"{v:.5f}" for v in train_data["X_tab"][i]] + [
                int(train_data["y_class"][i]),
                f"{train_data['y_bias'][i]:.5f}",
            ]
            w.writerow(row)

    eda_path = os.path.join(res_dir, "step1_dataset_eda.png")
    generate_eda_plot(train_data, test_data, eda_path)

    print(f"Saved NPZ dataset : {npz_path}")
    print(f"Saved CSV preview : {csv_preview}")
    print(f"Saved EDA plot    : {eda_path}")
    print(f"Train samples     : {train_data['X_tab'].shape} | Seq: {train_data['X_seq'].shape}")
    print(f"Val samples       : {val_data['X_tab'].shape}   | Seq: {val_data['X_seq'].shape}")
    print(f"Test samples      : {test_data['X_tab'].shape}  | Seq: {test_data['X_seq'].shape}")
    for split_name, d in [("Train", train_data), ("Val", val_data), ("Test (Figure-8)", test_data)]:
        cls, cnt = np.unique(d["y_class"], return_counts=True)
        dist = {int(c): int(k) for c, k in zip(cls, cnt)}
        print(f"  {split_name:16s} class counts -> {dist}")
    print(f"Unseen Figure-8 Stress Flight Heuristic 3D RMSE: "
          f"{np.sqrt(np.mean(test_eps[1]['heuristic_pos_errs']**2))*1000:.1f} mm")


if __name__ == "__main__":
    main()

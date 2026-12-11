# Step 1 Study Guide: Data Collection & Feature Engineering (From Scratch)

## 1. Why Data Quality Decides 80% of an ML Project
In drone localization, a model is only as trustworthy as its training data. A common mistake in student ML projects is **Data Leakage**—accidentally giving the model hints that would not exist in the real world (for example, feeding true drone coordinates `(x_gt, y_gt, z_gt)`, or shuffling random frames from the exact same trajectory into both train and test sets).

In **Project AETHER-ML**, we enforce **two strict ML engineering guarantees**:
1. **Zero Ground-Truth Leakage:** Every input feature in `src/features.py` is strictly *causal* and computable onboard a Jetson Orin Nano using only raw UWB distance measurements (`raw_range_m`), previous estimated positions (`prior_pos`), and DWM3000 signal diagnostics (`fp_power_drop_db`).
2. **Strict Trajectory-Level Train / Validation / Test Split:**
   - **Train Set:** `hover`, `circle`, and smooth random `waypoint` flights.
   - **Validation Set:** 3D `spiral` flights (used to tune hyperparameters and early stopping).
   - **Test Set:** Completely unseen `figure8` (Lemniscate) flights, including simultaneous multi-anchor blockage stress episodes.

---

## 2. How We Collect Data (2 Complementary Paths)
1. **Live Gazebo + PX4 Physics Recorder (`src/ros2_flight_recorder.py`):**
   - Subscribes to `/world/default/dynamic_pose/info` during live dual-drone flights (`start_sim.sh` + `fly_formation.sh`).
   - Logs true quadrotor 3D motion alongside ground-truth ranges to all 8 anchors (`A1`–`A8`) and the inter-drone peer link (`d12`).
2. **Physics-Matched UWB Multipath Dataset Generator (`src/generate_dataset.py`):**
   - Simulates 3 physical indoor radio propagation regimes matching IEEE 802.15.4z UWB hardware:
     - **Class 0 — Clean LOS:** Gaussian noise ($\sigma = 0.02\text{ m}$), zero multipath bias.
     - **Class 1 — Subtle Grazing NLOS ($+0.12\text{ m}$ to $+0.34\text{ m}$):** Diffraction around a table/shoulder. *Critically, this falls below our old heuristic rule (`> 0.35 m`), proving why rule-based systems fail!*
     - **Class 2 — Severe Blocked NLOS ($+0.36\text{ m}$ to $+1.60\text{ m}$):** Full human/wall blockage causing positive multipath reflection bias and elevated variance.

---

## 3. Engineered Features (14 Tabular + 12x6 Sequence Window)
Each sample represents one `(timestamp t, anchor i)` observation:
- **Kinematic Innovation (`innovation_m`, `abs_innovation_m`):** Difference between measured range and distance predicted from the previous filtered drone state.
- **Leave-One-Out Geometric Residual (`loo_residual_m`):** Solves 3D Gauss-Newton multilateration using the *other 7 anchors*, then measures how strongly anchor $i$ disagrees with the geometric consensus.
- **Cross-Anchor Consensus (`median_inno_diff_m`):** Separates drone acceleration (all anchors shift together) from single-anchor blockage (only anchor $i$ jumps).
- **Temporal Motion Derivatives (`range_rate_mps`, `range_accel_mps2`, rolling mean/std/max):** Captures sudden step jumps and multipath jitter over a $0.60\,\text{s}$ window.
- **Physical Geometry & RF Diagnostics (`anchor_z_m`, `est_elev_angle_deg`, `fp_power_drop_db`):** Low-height anchors ($z = 0.5\text{–}0.8\text{ m}$) and grazing angles experience more human occlusion; Qorvo DWM3000 chips also observe First-Path vs. Total-RX RSSI attenuation during NLOS.

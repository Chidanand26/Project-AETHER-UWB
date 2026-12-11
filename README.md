# Project AETHER-ML: Machine Learning for Cooperative UWB Multi-UAV Navigation

**Authors:** Chidanand Karennavar, Dr. Rakesh P. Tapaskar  
**Department of Automation and Robotics, KLE Technological University, Hubballi**

This repository adds an end-to-end **Multi-Stage Machine Learning Pipeline** on top of **Project AETHER** (Dual-UAV PX4 + Gazebo Harmonic + ROS 2 UWB Cooperative Localization):

## Pipeline Architecture (Step-by-Step)
1. **Step 1 — Data Collection & Feature Engineering (`src/generate_dataset.py`, `src/ros2_flight_recorder.py`)**
   - Records $50\,\text{Hz}$ telemetry from Gazebo/PX4 SITL or generates physics-matched multi-trajectory flights (`circle`, `hover`, `waypoint`, `spiral`, `figure8`).
   - Leakage-free **trajectory-based train/val/test split** (train on circle/hover/waypoints, test on unseen Figure-8).
   - Multi-regime multipath modeling: **Clean LOS**, **Subtle Grazing NLOS ($0.12\text{–}0.34\,\text{m}$)**, **Severe Blocked NLOS ($0.35\text{–}1.60\,\text{m}$)**, and **Simultaneous Multi-Anchor Occlusions**.
2. **Step 2 — Unsupervised Clustering & Pattern Discovery (`src/step2_clustering.py`)**
   - PCA visualization + K-Means, Gaussian Mixture Models (GMM), and DBSCAN to discover latent signal interference regimes and spatial error zones without labels.
3. **Step 3 — Supervised NLOS Classification (`src/step3_classification.py`)**
   - Compares Rule-Based Baseline vs. Logistic Regression, SVM, Random Forest, and PyTorch MLP / 1D-CNN on Binary & 3-Class NLOS detection.
4. **Step 4 — Supervised Regression & Temporal Sequence Bias Correction (`src/step4_regression.py`)**
   - Compares Ridge Regression, SVR, Random Forest Regressor, Gradient Boosting, and PyTorch Sequence Regressor (`GRU` / `1D-CNN`) to predict exact multipath error $\widehat{\Delta d}$ and uncertainty $\hat{\sigma}^2$.
5. **Step 5 — Closed-Loop Gazebo + PX4 Integration (`src/ml_uwb_solver.py`)**
   - Wires the trained ML classifier + bias regressor directly into weighted Gauss-Newton cooperative multilateration at $50\,\text{Hz}$ in ROS 2.
6. **Step 6 — Final Benchmarking & Publication Figures**
   - Generates learning curves, confusion matrices, ROC-AUC, RMSE comparison, and live flight 3D error CDFs.

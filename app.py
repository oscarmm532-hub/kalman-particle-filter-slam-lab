import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from particle_filter import run_particle_filter
from slam_simulator import generate_slam_scenario

st.set_page_config(
    page_title="Particle Filter 2D Localization & SLAM Lab",
    page_icon="🤖",
    layout="wide",
)

st.title("🤖 Particle Filter (SMC) 2D Localization & SLAM Lab")
st.markdown(
    "From-scratch **Sequential Monte Carlo / Particle Filter** built with **Python**, **NumPy**,"
    " **Matplotlib**, and **Streamlit** comparing **Systematic vs. Multinomial Resampling**,"
    " **Effective Sample Size (ESS)**, and trajectory **RMSE** against uncorrected odometry."
)

with st.sidebar:
  st.header("Filter & Sensor Controls")
  resample_method = st.selectbox("Resampling Strategy", ["systematic", "multinomial"], index=0)
  n_particles = st.slider("Number of Particles (N)", 60, 800, 300, 20)
  n_steps = st.slider("Trajectory Steps", 40, 140, 80, 10)
  n_landmarks = st.slider("Map Landmarks", 4, 18, 10, 1)
  range_noise = st.slider("Range Sensor Noise (m)", 0.10, 1.20, 0.35, 0.05)
  motion_noise_v = st.slider("Odometry Drift (v noise)", 0.02, 0.25, 0.08, 0.02)
  seed = st.number_input("Random Seed", min_value=1, max_value=999, value=42, step=1)

scenario = generate_slam_scenario(
    n_steps=n_steps,
    n_landmarks=n_landmarks,
    motion_noise_v=motion_noise_v,
    range_noise=range_noise,
    seed=int(seed),
)
res = run_particle_filter(
    scenario,
    n_particles=n_particles,
    resample_method=resample_method,
    range_std=max(range_noise, 0.15),
    seed=int(seed),
)

gain_pct = 100.0 * (1.0 - res["pf_rmse"] / max(res["dr_rmse"], 1e-6))

m1, m2, m3, m4 = st.columns(4)
m1.metric("Particle Filter RMSE", f"{res['pf_rmse']:.3f} m")
m2.metric("Odometry Drift RMSE", f"{res['dr_rmse']:.3f} m")
m3.metric("Error Reduction", f"{gain_pct:.1f}%")
m4.metric("Resampling Events", f"{len(res['resample_steps'])}", delta=f"{resample_method}")

col_map, col_diag = st.columns([1.25, 0.95])

with col_map:
  st.subheader("1. 2D Trajectory, Landmarks & Final Particle Cloud")
  fig1, ax1 = plt.subplots(figsize=(6.8, 5.4), dpi=120)
  tp = scenario["true_poses"]
  dr = scenario["dead_reck"]
  ep = res["est_poses"]
  lm = scenario["landmarks"]
  pts = res["final_particles"]

  ax1.scatter(lm[:, 0], lm[:, 1], marker="^", s=110, color="#f59e0b", edgecolor="#111827", zorder=5, label="Landmarks")
  ax1.scatter(pts[:, 0], pts[:, 1], s=10, color="#10b981", alpha=0.35, zorder=3, label="Final Particles")
  ax1.plot(tp[:, 0], tp[:, 1], color="#111827", linewidth=2.2, linestyle="-", label="Ground Truth")
  ax1.plot(dr[:, 0], dr[:, 1], color="#dc2626", linewidth=1.8, linestyle="--", label="Dead Reckoning (Odometry)")
  ax1.plot(ep[:, 0], ep[:, 1], color="#2563eb", linewidth=2.2, linestyle="-", label="Particle Filter Estimate")
  ax1.scatter(tp[0, 0], tp[0, 1], color="#111827", s=60, marker="o", zorder=6, label="Start")
  ax1.scatter(tp[-1, 0], tp[-1, 1], color="#2563eb", s=70, marker="X", zorder=6, label="End")

  ax1.set_xlabel("X Position (m)")
  ax1.set_ylabel("Y Position (m)")
  ax1.set_title(f"2D Localization ({n_particles} particles, {resample_method})", fontsize=10.3, fontweight="bold")
  ax1.set_aspect("equal", adjustable="datalim")
  ax1.legend(fontsize=7.6, loc="upper right", ncol=2)
  ax1.grid(True, linestyle="--", alpha=0.35)
  fig1.subplots_adjust(left=0.11, right=0.97, top=0.92, bottom=0.10)
  st.pyplot(fig1)
  plt.close(fig1)

with col_diag:
  st.subheader("2. Position Error & Effective Sample Size (ESS)")
  steps = np.arange(n_steps)
  fig2, (ax_err, ax_ess) = plt.subplots(2, 1, figsize=(5.8, 5.4), dpi=120, sharex=True)

  ax_err.plot(steps, res["dr_err"], color="#dc2626", linestyle="--", linewidth=1.9, label="Odometry Error (m)")
  ax_err.plot(steps, res["pf_err"], color="#2563eb", linewidth=2.1, label="Particle Filter Error (m)")
  ax_err.set_ylabel("Position Error (m)")
  ax_err.set_title("Localization Error Over Time", fontsize=10.1, fontweight="bold")
  ax_err.legend(fontsize=8.0, loc="upper left")
  ax_err.grid(True, linestyle="--", alpha=0.35)

  ax_ess.plot(steps, res["ess_history"], color="#10b981", linewidth=2.0, label="ESS")
  ax_ess.axhline(0.55 * n_particles, color="#f59e0b", linestyle=":", linewidth=1.5, label="Resample Threshold")
  ax_ess.set_xlabel("Time Step t")
  ax_ess.set_ylabel("ESS")
  ax_ess.set_ylim(0, n_particles * 1.08)
  ax_ess.legend(fontsize=8.0, loc="lower right")
  ax_ess.grid(True, linestyle="--", alpha=0.35)

  fig2.subplots_adjust(left=0.14, right=0.97, top=0.92, bottom=0.10, hspace=0.18)
  st.pyplot(fig2)
  plt.close(fig2)

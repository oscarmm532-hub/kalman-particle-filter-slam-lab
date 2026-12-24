# Particle Filter (SMC) 2D Localization & SLAM Lab

A from-scratch **Sequential Monte Carlo / Particle Filter** localization engine built with **Python**, **NumPy**, **Matplotlib**, and **Streamlit** for 2D robot tracking with noisy range-bearing landmarks, comparing **Systematic vs. Multinomial Resampling**, **Effective Sample Size (ESS)**, and trajectory **RMSE** against uncorrected odometry (*dead reckoning*).

🚀 **Live Demo:** [Try the Particle Filter 2D SLAM Lab Here](https://oscar-slam-particle-filter.streamlit.app/)

## Modular Particle Filter Architecture
```mermaid
flowchart LR
    A["2D Robot Scenario<br/>Landmarks & Noisy Odometry"] --> B["Kinematic Prediction<br/>Particle Cloud Propagation"]
    B --> C["Log-Likelihood Update<br/>Range & Bearing Measurements"]
    C --> D["Adaptive Resampling<br/>Systematic vs. Multinomial (ESS)"]
    D --> E["Trajectory Benchmarking<br/>PF RMSE vs. Dead Reckoning"]
```

## Project Structure
* `src/slam_simulator.py` — Generates a closed-loop 2D robot trajectory with distributed landmarks, noisy velocity/angular odometry drift, and range-bearing sensor measurements.
* `src/particle_filter.py` — Implements the from-scratch **Particle Filter** with log-sum-exp numerical stability, **ESS** tracking, adaptive **systematic** and **multinomial** resampling, and trajectory **RMSE** evaluation.
* `app.py` — Interactive Streamlit workstation with controls for resampling strategy, particle count ($N$), trajectory length, landmark density, and sensor/motion noise, plotting the 2D trajectory with the final particle cloud alongside position error and ESS curves.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Numerically Stable Importance Weighting:** Updates particle beliefs in log-space using the log-sum-exp trick to prevent weight underflow under tight sensor noise or high landmark counts.
* **Adaptive Resampling Strategies:** Triggers resampling only when `ESS` drops below 55% of the particle count, letting users directly compare low-variance **systematic** vs. **multinomial** resampling.
* **Odometry Drift Correction:** Benchmarks filtered pose estimates directly against open-loop *dead reckoning* to quantify real-time RMSE reduction.

<img width="938" height="417" alt="image" src="https://github.com/user-attachments/assets/8c9bf948-c6b1-4d1c-841b-c025157b7bed" />

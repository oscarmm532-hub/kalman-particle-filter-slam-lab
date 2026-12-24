import numpy as np
from slam_simulator import wrap_angle


def systematic_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """Resampling sistemático de baja varianza."""
  n = len(weights)
  positions = (rng.random() + np.arange(n)) / n
  indexes = np.zeros(n, dtype=int)
  cumulative_sum = np.cumsum(weights)
  i, j = 0, 0
  while i < n:
    if positions[i] < cumulative_sum[j]:
      indexes[i] = j
      i += 1
    else:
      j = min(j + 1, n - 1)
  return indexes


def multinomial_resample(weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
  """Resampling multinomial clásico."""
  return rng.choice(len(weights), size=len(weights), replace=True, p=weights)


def run_particle_filter(
    scenario: dict,
    n_particles: int = 300,
    resample_method: str = "systematic",
    motion_std_v: float = 0.14,
    motion_std_w: float = 0.09,
    range_std: float = 0.40,
    bearing_std: float = 0.08,
    ess_threshold_ratio: float = 0.55,
    seed: int = 42,
) -> dict:
  """Ejecuta un Filtro de Partículas (SMC) sobre el escenario 2D y calcula RMSE y ESS."""
  rng = np.random.default_rng(seed + 500)
  dt = scenario["dt"]
  landmarks = scenario["landmarks"]
  true_poses = scenario["true_poses"]
  controls = scenario["controls"]
  measurements = scenario["measurements"]
  n_steps = len(true_poses)

  # Inicializar partículas alrededor de la pose inicial conocida
  particles = np.zeros((n_particles, 3), dtype=float)
  particles[:, 0] = true_poses[0, 0] + rng.normal(0.0, 0.25, size=n_particles)
  particles[:, 1] = true_poses[0, 1] + rng.normal(0.0, 0.25, size=n_particles)
  particles[:, 2] = wrap_angle(true_poses[0, 2] + rng.normal(0.0, 0.08, size=n_particles))
  weights = np.full(n_particles, 1.0 / n_particles, dtype=float)

  est_poses = np.zeros((n_steps, 3), dtype=float)
  est_poses[0] = true_poses[0].copy()
  ess_history = [float(n_particles)]
  resample_steps = []

  inv_var_r = 1.0 / max(range_std**2, 1e-6)
  inv_var_b = 1.0 / max(bearing_std**2, 1e-6)

  for t in range(n_steps - 1):
    v_cmd, w_cmd = controls[t]
    v_s = v_cmd + rng.normal(0.0, motion_std_v, size=n_particles)
    w_s = w_cmd + rng.normal(0.0, motion_std_w, size=n_particles)

    # 1. Predicción cinemática
    particles[:, 0] += v_s * dt * np.cos(particles[:, 2])
    particles[:, 1] += v_s * dt * np.sin(particles[:, 2])
    particles[:, 2] = wrap_angle(particles[:, 2] + w_s * dt)

    # 2. Actualización de log-verosimilitud con todos los landmarks medidos
    log_w = np.log(np.maximum(weights, 1e-300))
    for lm_idx, z_dist, z_bear in measurements[t]:
      lx, ly = landmarks[lm_idx]
      dx = lx - particles[:, 0]
      dy = ly - particles[:, 1]
      pred_dist = np.hypot(dx, dy)
      pred_bear = wrap_angle(np.arctan2(dy, dx) - particles[:, 2])

      err_r = z_dist - pred_dist
      err_b = wrap_angle(z_bear - pred_bear)
      log_w += -0.5 * (err_r**2 * inv_var_r + err_b**2 * inv_var_b)

    # Estabilidad numérica (log-sum-exp)
    log_w -= np.max(log_w)
    weights = np.exp(log_w)
    w_sum = np.sum(weights)
    if w_sum <= 1e-300 or not np.isfinite(w_sum):
      weights = np.full(n_particles, 1.0 / n_particles, dtype=float)
    else:
      weights /= w_sum

    # 3. Estimación media ponderada de la pose
    est_x = float(np.sum(weights * particles[:, 0]))
    est_y = float(np.sum(weights * particles[:, 1]))
    sin_th = float(np.sum(weights * np.sin(particles[:, 2])))
    cos_th = float(np.sum(weights * np.cos(particles[:, 2])))
    est_poses[t + 1] = [est_x, est_y, float(np.arctan2(sin_th, cos_th))]

    # 4. ESS y resampling adaptativo
    ess = float(1.0 / np.sum(weights**2))
    ess_history.append(ess)
    if ess < ess_threshold_ratio * n_particles:
      if resample_method == "multinomial":
        idx = multinomial_resample(weights, rng)
      else:
        idx = systematic_resample(weights, rng)
      particles = particles[idx].copy()
      weights = np.full(n_particles, 1.0 / n_particles, dtype=float)
      resample_steps.append(t + 1)

  pf_err = np.hypot(est_poses[:, 0] - true_poses[:, 0], est_poses[:, 1] - true_poses[:, 1])
  dr_err = np.hypot(
      scenario["dead_reck"][:, 0] - true_poses[:, 0],
      scenario["dead_reck"][:, 1] - true_poses[:, 1],
  )

  return {
      "est_poses": est_poses,
      "final_particles": particles,
      "final_weights": weights,
      "ess_history": np.array(ess_history),
      "resample_steps": resample_steps,
      "pf_err": pf_err,
      "dr_err": dr_err,
      "pf_rmse": float(np.sqrt(np.mean(pf_err**2))),
      "dr_rmse": float(np.sqrt(np.mean(dr_err**2))),
  }

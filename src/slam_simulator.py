import numpy as np


def wrap_angle(angle: np.ndarray | float) -> np.ndarray | float:
  """Envuelve ángulos al rango [-pi, pi]."""
  return (angle + np.pi) % (2.0 * np.pi) - np.pi


def generate_slam_scenario(
    n_steps: int = 80,
    n_landmarks: int = 10,
    motion_noise_v: float = 0.08,
    motion_noise_w: float = 0.05,
    range_noise: float = 0.35,
    bearing_noise: float = 0.06,
    seed: int = 42,
) -> dict:
  """Simula un robot 2D con landmarks, odometría con deriva y sensores rango-rumbo."""
  rng = np.random.default_rng(seed)

  # Landmarks distribuidos en el entorno 2D
  angles_lm = np.linspace(0.0, 2.0 * np.pi, n_landmarks, endpoint=False)
  radii_lm = rng.uniform(5.5, 11.5, size=n_landmarks)
  landmarks = np.column_stack([radii_lm * np.cos(angles_lm), radii_lm * np.sin(angles_lm)])

  dt = 0.45
  true_poses = np.zeros((n_steps, 3), dtype=float)  # [x, y, theta]
  dead_reck = np.zeros((n_steps, 3), dtype=float)
  true_poses[0] = np.array([0.0, -7.0, 0.0])
  dead_reck[0] = true_poses[0].copy()

  controls = np.zeros((n_steps - 1, 2), dtype=float)  # [v, w]
  measurements = []

  for t in range(n_steps - 1):
    # Trayectoria curva suave tipo circuito cerrado
    v_true = 1.65 + 0.25 * np.sin(0.18 * t)
    w_true = 0.24 + 0.09 * np.cos(0.14 * t)

    # Pose real sin ruido
    x, y, th = true_poses[t]
    nx = x + v_true * dt * np.cos(th)
    ny = y + v_true * dt * np.sin(th)
    nth = float(wrap_angle(th + w_true * dt))
    true_poses[t + 1] = [nx, ny, nth]

    # Odometría ruidosa reportada por el robot
    v_noisy = v_true + rng.normal(0.0, motion_noise_v)
    w_noisy = w_true + rng.normal(0.0, motion_noise_w)
    controls[t] = [v_noisy, w_noisy]

    dx, dy, dth = dead_reck[t]
    dead_reck[t + 1] = [
        dx + v_noisy * dt * np.cos(dth),
        dy + v_noisy * dt * np.sin(dth),
        float(wrap_angle(dth + w_noisy * dt)),
    ]

    # Mediciones de rango y ángulo hacia todos los landmarks en el paso t+1
    step_z = []
    for lm_idx, (lx, ly) in enumerate(landmarks):
      dist = float(np.hypot(lx - nx, ly - ny))
      bear = float(wrap_angle(np.arctan2(ly - ny, lx - nx) - nth))
      z_dist = max(0.05, dist + rng.normal(0.0, range_noise))
      z_bear = float(wrap_angle(bear + rng.normal(0.0, bearing_noise)))
      step_z.append((lm_idx, z_dist, z_bear))
    measurements.append(step_z)

  return {
      "dt": dt,
      "landmarks": landmarks,
      "true_poses": true_poses,
      "dead_reck": dead_reck,
      "controls": controls,
      "measurements": measurements,
  }

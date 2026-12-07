import numpy as np

# euler angle rates to body angular velocity
def _euler_rate_matrix(phi, theta): 
  c_phi, s_phi = np.cos(phi), np.sin(phi)
  c_th, s_th = np.cos(theta), np.sin(theta)
  if abs(c_th) < 1e-3:
    c_th = 1e-3 * np.sign(c_th if c_th != 0 else 1.0)
  t_th = np.tan(theta)
  return np.array(
      [
          [1.0, s_phi * t_th, c_th * t_th],
          [0.0, c_phi, -s_phi],
          [0.0, -s_phi / c_th, c_phi / c_th],
      ],
      dtype=np.float64,
  )


# body z-axis thrust to world-frame acceleration
def _body_z_to_world_acc(u1, phi, theta, psi, m, g): 
  """World acceleration from collective thrust u1 along body z, minus gravity."""
  c_phi, s_phi = np.cos(phi), np.sin(phi)
  c_th, s_th = np.cos(theta), np.sin(theta)
  c_psi, s_psi = np.cos(psi), np.sin(psi)

  bx = c_psi * s_th * c_phi + s_psi * s_phi
  by = s_psi * s_th * c_phi - c_psi * s_phi
  bz = c_th * c_phi

  acc_thrust = (u1 / max(m, 1e-6)) * np.array([bx, by, bz], dtype=np.float64)
  return acc_thrust - np.array([0.0, 0.0, g], dtype=np.float64) # subtract gravity


class QuadEKF: # 9 state EKF: [px, py, pz, vx, vy, vz, phi, theta, psi]

  def __init__(
      self,
      dt,
      m=0.027,
      g=9.81,
      q_diag=None,
      r_diag=None,
      gyro_noise_std=0.015,
      rng=None,
  ):
    self.dt = float(dt) 
    self.m = float(m)
    self.g = float(g)
    self.gyro_noise_std = float(gyro_noise_std)
    self.rng = np.random.default_rng() if rng is None else rng

    if q_diag is None: # process noise covariance
      q_diag = [
          1e-5, 1e-5, 1e-5,   # pos
          2e-3, 2e-3, 2e-3,   # vel
          1e-4, 1e-4, 2e-4,   # euler angles
      ]
    if r_diag is None: # measurement noise covariance
      r_diag = [
          0.02**2, 0.02**2, 0.02**2,   # pos (~2 cm std)
          0.05**2, 0.05**2, 0.05**2,   # vel (~0.05 m/s std)
          0.03**2, 0.03**2, 0.04**2,   # euler angles (~1.7-2.3 deg std)
      ]

    self.Q = np.diag(np.asarray(q_diag, dtype=np.float64)) # process noise covariance
    self.R = np.diag(np.asarray(r_diag, dtype=np.float64)) # measurement noise covariance
    self.I = np.eye(9, dtype=np.float64) # identity matrix

    self.x = np.zeros(9, dtype=np.float64) # state vector: [px, py, pz, vx, vy, vz, phi, theta, psi]
    self.P = np.eye(9, dtype=np.float64) * 0.1 # initial state covariance

  def reset(self, init_state=None, p_init=0.05): # reset EKF state and covariance
    if init_state is None: # initialize to zero state
      self.x = np.zeros(9, dtype=np.float64) 
    else: # initialize to provided state
      self.x = np.asarray(init_state, dtype=np.float64).copy()
    self.P = np.eye(9, dtype=np.float64) * float(p_init) # initial state covariance

  def _f(self, state, u1, gyro_rates): # state transition function for EKF
    px, py, pz, vx, vy, vz, phi, theta, psi = state
    acc = _body_z_to_world_acc(u1, phi, theta, psi, self.m, self.g) # compute world-frame acceleration from body thrust and orientation
    euler_dot = _euler_rate_matrix(phi, theta) @ np.asarray( # compute euler angle rates from body angular velocity
        gyro_rates, dtype=np.float64
    )

    next_state = np.array( # compute next state using kinematic equations
        [
            px + vx * self.dt + 0.5 * acc[0] * self.dt**2,
            py + vy * self.dt + 0.5 * acc[1] * self.dt**2,
            pz + vz * self.dt + 0.5 * acc[2] * self.dt**2,
            vx + acc[0] * self.dt,
            vy + acc[1] * self.dt,
            vz + acc[2] * self.dt,
            phi + euler_dot[0] * self.dt,
            theta + euler_dot[1] * self.dt,
            psi + euler_dot[2] * self.dt,
        ],
        dtype=np.float64,
    )

    next_state[8] = (next_state[8] + np.pi) % (2.0 * np.pi) - np.pi # wrap yaw angle to [-pi, pi]
    return next_state

  def _jacobian_F(self, state, u1, gyro_rates, eps=1e-6): # compute Jacobian of state transition function for EKF
    F = np.zeros((9, 9), dtype=np.float64) 
    f0 = self._f(state, u1, gyro_rates)
    for i in range(9): 
      perturbed = state.copy() 
      perturbed[i] += eps
      f1 = self._f(perturbed, u1, gyro_rates)
      F[:, i] = (f1 - f0) / eps
    return F

  def predict(self, u1, gyro_rates, add_gyro_noise=True): # predict next state and covariance using EKF
    rates = np.asarray(gyro_rates, dtype=np.float64)
    if add_gyro_noise and self.gyro_noise_std > 0.0:
      rates = rates + self.rng.normal(0.0, self.gyro_noise_std, size=3)

    F = self._jacobian_F(self.x, u1, rates) # compute Jacobian of state transition function
    self.x = self._f(self.x, u1, rates)
    self.P = F @ self.P @ F.T + self.Q
    return self.x.copy()

  def update(self, meas_9, meas_mask=None): # update EKF with a 9D measurement
    """Update EKF with a 9D measurement.

    meas_mask: optional 9-element boolean/0-1 mask indicating which channels
               are valid this step (e.g., set indices 0..2 to False to simulate
               a position/"GPS" dropout).
    """
    z = np.asarray(meas_9, dtype=np.float64)
    if meas_mask is None: # if no mask is provided, assume all measurements are valid
      active = np.arange(9)
    else: # if a mask is provided, select only the valid measurements
      mask_arr = np.asarray(meas_mask, dtype=bool) 
      active = np.flatnonzero(mask_arr)

    if active.size == 0:
      return self.x.copy()

    H_sub = np.eye(9, dtype=np.float64)[active]
    R_sub = self.R[np.ix_(active, active)]
    z_sub = z[active]

    y = z_sub - (H_sub @ self.x)
    for idx_local, idx_state in enumerate(active):
      if idx_state == 8:  # yaw wrap
        y[idx_local] = (y[idx_local] + np.pi) % (2.0 * np.pi) - np.pi

    S = H_sub @ self.P @ H_sub.T + R_sub
    K = self.P @ H_sub.T @ np.linalg.inv(S)

    self.x = self.x + K @ y
    self.x[8] = (self.x[8] + np.pi) % (2.0 * np.pi) - np.pi
    self.P = (self.I - K @ H_sub) @ self.P
    return self.x.copy()


if __name__ == "__main__":
  # Quick standalone sanity check with a temporary position dropout (steps 40..80)
  dt = 1.0 / 240.0
  m, g = 0.027, 9.81
  rng = np.random.default_rng(7)
  ekf = QuadEKF(dt=dt, m=m, g=g, gyro_noise_std=0.02, rng=rng)

  true_state = np.array([0.0, 0.0, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
  ekf.reset(true_state)
  u1_hover = m * g

  pos_noise_std = np.array([0.02, 0.02, 0.02])
  meas_std = np.array([0.02, 0.02, 0.02, 0.05, 0.05, 0.05, 0.03, 0.03, 0.04])

  for step in range(120):
    gyro = np.array([0.0, 0.0, 0.05])
    # Advance a simple synthetic reference state
    true_state = ekf._f(true_state, u1_hover, gyro)
    ekf.predict(u1_hover, gyro, add_gyro_noise=True)

    noisy_z = true_state + rng.normal(0.0, meas_std)
    pos_available = not (40 <= step < 80)
    mask = [pos_available, pos_available, pos_available, True, True, True, True, True, True]
    est = ekf.update(noisy_z, meas_mask=mask)

    if step in (0, 39, 60, 79, 119):
      pos_err = np.linalg.norm(est[0:3] - true_state[0:3])
      p_pos_trace = np.trace(ekf.P[0:3, 0:3])
      print(
          f"step={step:3d} | pos_on={str(pos_available):5s} | "
          f"pos_err={pos_err:.4f} m | P_pos_trace={p_pos_trace:.6f}"
      )
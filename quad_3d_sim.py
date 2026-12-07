import time
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
import numpy as np
import pybullet as p
from ekf import QuadEKF


def euler_rate_matrix(phi, theta):
  c_phi, s_phi = np.cos(phi), np.sin(phi)
  c_th, s_th = np.cos(theta), np.sin(theta)
  if abs(c_th) < 1e-3:
    c_th = 1e-3 * np.sign(c_th if c_th != 0 else 1.0)
  t_th = np.tan(theta)

  return np.array([
      [1.0, s_phi * t_th, c_th * t_th],
      [0.0, c_phi, -s_phi],
      [0.0, -s_phi/c_th, c_phi/c_th],
  ])


class PID1D:

  def __init__(self, kp, ki, kd, dt, i_lim=2.0):
    self.kp = kp
    self.ki = ki
    self.kd = kd
    self.dt = dt
    self.i_lim = i_lim
    self.integral = 0.0
    self.prev_err = None

  def reset(self):
    self.integral = 0.0
    self.prev_err = None

  def step(self, err, err_dot=None):
    self.integral = float(np.clip(self.integral + err*self.dt, -self.i_lim, self.i_lim))
    if err_dot is None:
      err_dot = 0.0 if self.prev_err is None else (err - self.prev_err) / self.dt
    self.prev_err = err
    return self.kp * err + self.ki * self.integral + self.kd * err_dot


def thrusts_to_rpm(u1, u2, u3, u4, L, kf, km, low_rpm, high_rpm):
  arm = L / np.sqrt(2.0)
  yaw_scale = max(km / max(kf, 1e-15), 1e-6)
  M = np.array([
      [1.0, 1.0, 1.0, 1.0],
      [-arm, -arm, arm, arm],
      [-arm, arm, arm, -arm],
      [-yaw_scale, yaw_scale, -yaw_scale, yaw_scale],
  ])
  thrusts = np.clip(np.linalg.solve(M, np.array([u1, u2, u3, u4])), 0.0, None)
  rpm = np.sqrt(thrusts / kf) * (60.0 / (2.0 * np.pi))
  return np.clip(rpm, low_rpm, high_rpm).astype(np.float32)


def main():
  env = HoverAviary(gui=True, obs=ObservationType.KIN, act=ActionType.RPM)
  obs, _ = env.reset()
  
  client_id = env.getPyBulletClient()
  p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0, physicsClientId=client_id)

  dt = 1.0 / env.CTRL_FREQ
  m, g = 0.027, 9.81
  L, kf, km = 0.0397, 3.16e-10, 7.94e-12
  ixx, iyy, izz = 1.4e-5, 1.4e-5, 2.2e-5
  low_rpm = float(np.min(env.action_space.low))
  high_rpm = float(np.max(env.action_space.high))

  rng = np.random.default_rng(42)
  meas_std = np.array([0.02, 0.02, 0.02, 0.05, 0.05, 0.05, 0.03, 0.03, 0.04])
  ekf = QuadEKF(dt=dt, m=m, g=g, gyro_noise_std=0.015, rng=rng)
  ekf.reset(obs[0, 0:9])
  u1_prev = m * g

  target_pos = np.array([0.5, -0.3, 1.0])
  yaw_d = 0.0

  pid_x = PID1D(kp=2.5, ki=0.1, kd=2.2, dt=dt)
  pid_y = PID1D(kp=2.5, ki=0.1, kd=2.2, dt=dt)
  pid_z = PID1D(kp=4.0, ki=0.3, kd=3.0, dt=dt)
  pid_phi = PID1D(kp=20.0, ki=0.5, kd=3.5, dt=dt)
  pid_theta = PID1D(kp=20.0, ki=0.5, kd=3.5, dt=dt)
  pid_psi = PID1D(kp=12.0, ki=0.1, kd=2.5, dt=dt)

  try:
    for step in range(960):
      true_x, true_y, true_z = obs[0, 0:3]
      _, _, _ = obs[0, 3:6]
      _, _, _ = obs[0, 6:9]
      p_rate, q_rate, r_rate = obs[0, 9:12]

      noisy_meas = obs[0, 0:9] + rng.normal(0.0, meas_std)
      ekf.predict(u1_prev, [p_rate, q_rate, r_rate], add_gyro_noise=True)
      est = ekf.update(noisy_meas)
      x, y, z = obs[0, 0:3]
      phi, theta, psi = obs[0, 3:6]
      vx, vy, vz = obs[0, 6:9]
      p_rate, q_rate, r_rate = obs[0, 9:12]

      p.resetDebugVisualizerCamera(
          cameraDistance=0.65,
          cameraYaw=40.0,
          cameraPitch=-22.0,
          cameraTargetPosition=[float(x), float(y), float(z)],
          physicsClientId=client_id,
      )

      mu_x = pid_x.step(target_pos[0] - x, -vx)
      mu_y = pid_y.step(target_pos[1] - y, -vy)
      mu_z = pid_z.step(target_pos[2] - z, -vz)


      u1 = m * np.sqrt(mu_x**2 + mu_y**2 + (mu_z + g)**2)
      u1_safe = max(u1, 1e-6)

      c_yaw, s_yaw = np.cos(yaw_d), np.sin(yaw_d)
      sin_phi_d = np.clip( (m/ u1_safe) * (mu_x * s_yaw - mu_y * c_yaw), -0.45, 0.45)
      phi_d = np.arcsin(sin_phi_d)

      c_phi_d = max(np.cos(phi_d), 1e-3)
      sin_theta_d = np.clip(
        (m / (u1_safe * c_phi_d)) * (mu_x * c_yaw + mu_y * s_yaw), -0.45, 0.45
      )
      theta_d = np.arcsin(sin_theta_d)

      euler_rates = euler_rate_matrix(phi, theta) @ np.array(
        [p_rate, q_rate, r_rate]
      )
      phi_dot, theta_dot, psi_dot = euler_rates

      u2 = ixx + pid_phi.step(phi_d - phi, -phi_dot)
      u3 = iyy + pid_theta.step(theta_d - theta, -theta_dot)
      u4 = izz + pid_psi.step(yaw_d - psi, -psi_dot)


      rpm_vec = thrusts_to_rpm(
          u1, u2, u3, u4, L, kf, km, low_rpm, high_rpm
      )
      action = rpm_vec.reshape(env.action_space.shape)

      obs, _, terminated, truncated, _ = env.step(
          rpm_vec.reshape(env.action_space.shape)
      )
      time.sleep(1.0 / 60.0)

      u1_prev = float(u1)

      if terminated or truncated:
        obs, _ = env.reset()
        ekf.reset(obs[0, 0:9])
        u1_prev = m * g
        for pid in (pid_x, pid_y, pid_z, pid_phi, pid_theta, pid_psi):
          pid.reset()
  finally:
    env.close()


if __name__ == "__main__":
  main()

import time
from gym_pybullet_drones.envs.HoverAviary import HoverAviary
from gym_pybullet_drones.utils.enums import ActionType, ObservationType
import numpy as np


class AltitudePID:

  def __init__(self, kp=800.0, ki=150.0, kd=350.0, dt=1.0 / 240.0):
    self.kp = kp
    self.ki = ki
    self.kd = kd
    self.dt = dt
    self.integral = 0.0
    self.prev_error = None

  def reset(self):
    self.integral = 0.0
    self.prev_error = None

  def compute(self, z_target, z_current):
    error = float(z_target - z_current)
    self.integral = float(np.clip(self.integral + error * self.dt, -2.0, 2.0))

    if self.prev_error is None:
      derivative = 0.0
    else:
      derivative = (error - self.prev_error) / self.dt

    self.prev_error = error
    return self.kp * error + self.ki * self.integral + self.kd * derivative


def main():
  env = HoverAviary(
      gui=True,
      obs=ObservationType.KIN,
      act=ActionType.RPM,
  )
  obs, _ = env.reset()
  print("Initial obs shape:", obs.shape, "Action space shape:", env.action_space.shape)

  dt = 1.0 / env.CTRL_FREQ
  pid = AltitudePID(kp=800.0, ki=150.0, kd=350.0, dt=dt)

  low_flat = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
  high_flat = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
  hover_rpm = float(np.mean(high_flat)) * 0.55
  z_target = 1.0

  try:
    for step in range(480):
      # In HoverAviary KIN obs, [0, 2] is the drone's z altitude in meters
      z_curr = float(obs[0, 2])
      u_z = pid.compute(z_target, z_curr)

      rpm_vec = np.clip(hover_rpm + u_z, low_flat, high_flat).astype(np.float32)
      action = rpm_vec.reshape(env.action_space.shape)

      obs, reward, terminated, truncated, _ = env.step(action)
      time.sleep(1.0 / 60.0)

      if step % 60 == 0:
        print(f"Step {step:3d} | z={z_curr:.3f} m | target={z_target:.2f} m")

      if step % 20 == 0:
        print( f"t={step*dt:.2f}s | z={z_curr:.3f} | err={z_target - z_curr:+.3f} |"f" u_z={u_z:+.1f}")


      if terminated or truncated:
        obs, _ = env.reset()
        pid.reset()
  finally:
    env.close()


if __name__ == "__main__":
  main()

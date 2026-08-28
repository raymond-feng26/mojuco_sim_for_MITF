"""
Standalone Go2 RL Controller for custom MuJoCo physics loops.
Extracts observations from raw mujoco.MjModel/MjData and outputs PD torques.
"""

import os
import torch
import numpy as np
import mujoco


class Go2RLController:
    """Go2 RL Policy Controller for velocity tracking tasks.

    Usage:
        controller = Go2RLController(policy_path="path/to/model.pt")
        while viewer.is_running():
            tau = controller.step(model, data, command=[1.0, 0.0, 0.0])
            data.ctrl[:] = tau
            mujoco.mj_step(model, data)
            viewer.sync()
    """

    def __init__(
        self,
        policy_path: str,
        default_angles: list = None,
        kps: list = None,
        kds: list = None,
        action_scale: float = 0.25,
        lin_vel_scale: float = 2.0,
        ang_vel_scale: float = 0.25,
        dof_pos_scale: float = 1.0,
        dof_vel_scale: float = 0.05,
        cmd_scale: list = None,
        num_actions: int = 12,
        control_decimation: int = 10,
        ang_vel_frame: str = "raw",
    ):
        """
        Initialize the Go2 RL Controller.
        """
        # Load policy
        self.policy = torch.jit.load(policy_path)

        self.num_actions = num_actions
        self.num_obs = 45  # ang_vel(3) + gravity(3) + cmd(3) + qj(12) + dqj(12) + prev_action(12)
        self.control_decimation = control_decimation

        # Default gains from deploy config
        self.default_angles = np.array(default_angles or [
            0.1, 0.8, -1.5, -0.1, 0.8, -1.5,
            0.1, 1.0, -1.5, -0.1, 1.0, -1.5
        ], dtype=np.float32)

        self.kps = np.array(kps or [20.0] * 12, dtype=np.float32)
        self.kds = np.array(kds or [0.5] * 12, dtype=np.float32)

        self.action_scale = action_scale
        self.lin_vel_scale = lin_vel_scale
        self.ang_vel_scale = ang_vel_scale
        self.dof_pos_scale = dof_pos_scale
        self.dof_vel_scale = dof_vel_scale
        self.cmd_scale = np.array(cmd_scale or [2.0, 2.0, 0.25], dtype=np.float32)
        if ang_vel_frame not in ("local", "raw"):
            raise ValueError("ang_vel_frame must be 'local' or 'raw'")
        self.ang_vel_frame = ang_vel_frame

        # State
        self.last_action = np.zeros(num_actions, dtype=np.float32)
        self.obs = np.zeros(self.num_obs, dtype=np.float32)
        self._step_counter = 0
        self._current_action = np.zeros(num_actions, dtype=np.float32)  # Holds last computed action
        self._target_dof_pos = self.default_angles.copy()  # Current target positions
        self._current_cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def _get_gravity_orientation(self, quat: np.ndarray) -> np.ndarray:
        """Compute gravity orientation from quaternion."""
        qw, qx, qy, qz = quat[0], quat[1], quat[2], quat[3]
        gravity = np.zeros(3)
        gravity[0] = 2 * (-qz * qx + qw * qy)
        gravity[1] = -2 * (qz * qy + qw * qx)
        gravity[2] = 1 - 2 * (qw * qw + qz * qz)
        return gravity

    def _pd_control(self, target_q: np.ndarray, q: np.ndarray,
                    target_dq: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """PD control to compute torques."""
        return (target_q - q) * self.kps + (target_dq - dq) * self.kds

    def _quat_rotate_inverse(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Rotate vector by inverse of quaternion."""
        q_w = q[0]
        q_vec = q[1:]
        a = v * (2.0 * q_w ** 2 - 1.0)
        b = np.cross(q_vec, v) * q_w * 2.0
        c = q_vec * np.dot(q_vec, v) * 2.0
        return a - b + c

    def reset(self):
        """Reset controller state."""
        self.last_action = np.zeros(self.num_actions, dtype=np.float32)
        self.obs = np.zeros(self.num_obs, dtype=np.float32)
        self._step_counter = 0
        self._current_action = np.zeros(self.num_actions, dtype=np.float32)
        self._target_dof_pos = self.default_angles.copy()
        self._current_cmd = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def _update_policy(self, model: mujoco.MjModel, data: mujoco.MjData):
        """Run policy inference and update target positions."""
        # Extract raw sensor data from MuJoCo
        qj = data.qpos[7:7 + self.num_actions]
        dqj = data.qvel[6:6 + self.num_actions]
        quat = data.qpos[3:7]

        # Linear and angular velocity in world frame
        lin_vel = data.qvel[:3]
        ang_vel = data.qvel[3:6]

        # Transform to local frame
        local_vel = self._quat_rotate_inverse(quat, lin_vel)
        local_ang_vel = self._quat_rotate_inverse(quat, ang_vel)

        # Compute gravity orientation
        gravity_orientation = self._get_gravity_orientation(quat)

        # Scale inputs
        qj_scaled = (qj - self.default_angles) * self.dof_pos_scale
        dqj_scaled = dqj * self.dof_vel_scale
        # The upstream MuJoCo deploy script feeds raw MuJoCo angular velocity
        # into the policy. Using local/body-frame angular velocity makes yawed
        # approaches unstable for the current exported policy.
        if self.ang_vel_frame == "raw":
            ang_vel_obs = ang_vel
        else:
            ang_vel_obs = local_ang_vel
        ang_vel_scaled = ang_vel_obs * self.ang_vel_scale

        # Build observation vector
        self.obs[:3] = ang_vel_scaled
        self.obs[3:6] = gravity_orientation
        self.obs[6:9] = self._current_cmd * self.cmd_scale
        self.obs[9:9 + self.num_actions] = qj_scaled
        self.obs[9 + self.num_actions:9 + 2 * self.num_actions] = dqj_scaled
        self.obs[9 + 2 * self.num_actions:9 + 3 * self.num_actions] = self.last_action

        # Policy inference
        obs_tensor = torch.from_numpy(self.obs).unsqueeze(0)
        result = self.policy(obs_tensor)

        # Handle both single output and MoE tuple output
        if isinstance(result, tuple):
            action, _ = result
            action = action.detach().numpy().squeeze()
        else:
            action = result.detach().numpy().squeeze()

        # Store action for the next observation's prev_action slot.
        self.last_action = action.copy()
        self._current_action = action.copy()

        # Transform action to target joint positions
        self._target_dof_pos = action * self.action_scale + self.default_angles

    def step(self, model: mujoco.MjModel, data: mujoco.MjData,
             command: list = None,
             target_yaw: float = None,
             yaw_kp: float = 0.5,
             yaw_limit: float = 0.3) -> np.ndarray:
        """
        Run one step of the RL policy and return torques.

        Policy is only updated every control_decimation steps (matching original deploy).
        Torques are computed every step.

        Args:
            command: [vx, vy, wz] base velocity command.
            target_yaw: if provided, P-control yaw toward this target (overrides cmd[2]).
            yaw_kp: P-gain for yaw correction.
            yaw_limit: max yaw correction magnitude (clip range).
        """
        if command is not None:
            cmd = np.array(command, dtype=np.float32).copy()
            if target_yaw is not None:
                quat = data.qpos[3:7]
                current_yaw = np.arctan2(
                    2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                    1.0 - 2.0 * (quat[2] ** 2 + quat[3] ** 2)
                )
                yaw_err = target_yaw - current_yaw
                yaw_err = (yaw_err + np.pi) % (2.0 * np.pi) - np.pi
                cmd[2] = float(np.clip(yaw_err * yaw_kp, -yaw_limit, yaw_limit))
            self._current_cmd = cmd

        # Only update policy every control_decimation steps
        if self._step_counter % self.control_decimation == 0:
            self._update_policy(model, data)

        self._step_counter += 1

        # Compute torques from current target positions
        qj = data.qpos[7:7 + self.num_actions]
        dqj = data.qvel[6:6 + self.num_actions]

        torques = self._pd_control(
            self._target_dof_pos, qj,
            np.zeros_like(self.kds), dqj
        )

        return torques


# Helper function to create controller from go2_rl_gym repo
def create_go2_controller(
    repo_path: str = None,
    policy_name: str = "go2_moe_cts_high_slope_thre_164k_0.6715.pt",
    task: str = "mujoco",
    ang_vel_frame: str = "raw",
) -> Go2RLController:
    """
    Factory function to create a Go2RLController from go2_rl_gym repo.
    """
    if repo_path is None:
        repo_path = os.environ.get("GO2_RL_GYM_ROOT")
        if repo_path is None:
            raise ValueError("Must specify repo_path or set GO2_RL_GYM_ROOT env var")

    if task == "mujoco":
        if os.path.isabs(policy_name):
            policy_path = policy_name
        else:
            policy_path = os.path.join(repo_path, "deploy", "pre_train", "go2", policy_name)
        config_path = os.path.join(repo_path, "deploy", "deploy_mujoco", "configs", "go2.yaml")
    elif task == "real":
        if os.path.isabs(policy_name):
            policy_path = policy_name
        else:
            policy_path = os.path.join(repo_path, "deploy", "pre_train", "go2", policy_name)
        config_path = os.path.join(repo_path, "deploy", "deploy_real", "configs", "go2.yaml")
    else:
        raise ValueError(f"Unknown task: {task}")

    if not os.path.exists(policy_path):
        raise FileNotFoundError(f"Policy not found: {policy_path}")

    import yaml

    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    controller = Go2RLController(
        policy_path=policy_path,
        default_angles=config["default_angles"],
        kps=config["kps"],
        kds=config["kds"],
        action_scale=config["action_scale"],
        lin_vel_scale=config["lin_vel_scale"],
        ang_vel_scale=config["ang_vel_scale"],
        dof_pos_scale=config["dof_pos_scale"],
        dof_vel_scale=config["dof_vel_scale"],
        cmd_scale=config["cmd_scale"],
        control_decimation=config.get("control_decimation", 10),
        ang_vel_frame=ang_vel_frame,
    )

    return controller

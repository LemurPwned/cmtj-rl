import os
import uuid
from typing import Any, Dict, Optional, Tuple

import gym
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pygame
from matplotlib.animation import FuncAnimation

import wandb


class SkyrmionBoxEnv(gym.Env):
    """
    Gym environment for skyrmion motion in a 2D box using Thiele's equation.

    The skyrmion moves under the influence of applied current and must reach
    a target location within a specified tolerance.

    Thiele's equation: G × v + α D · v + F = 0
    Where:
    - G is the gyrovector (topological charge dependent)
    - α is the Gilbert damping parameter
    - D is the dissipation tensor
    - F is the force (from current)
    - v is the velocity
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(
        self,
        box_width: float = 10.0,  # μm
        box_height: float = 10.0,  # μm
        max_steps: int = 1000,
        target_tolerance: float = 0.5,  # μm
        dt: float = 1e-12,  # time step in seconds
        # Physical parameters
        topological_charge: int = -1,
        gilbert_damping: float = 0.1,
        spin_hall_angle: float = 0.1,
        current_density_scale: float = 1e12,  # A/m²
        gyromagnetic_ratio: float = 1.76e11,  # rad/(s·T)
        saturation_magnetization: float = 1e6,  # A/m
        thickness: float = 1e-9,  # m
        render_mode: str | None = "rgb_array",
        dry: bool = False,
    ):
        super().__init__()
        self.dry = dry
        # Environment parameters
        self.box_width = box_width
        self.box_height = box_height
        self.max_steps = max_steps
        self.target_tolerance = target_tolerance
        self.dt = dt

        # Physical parameters
        self.Q = topological_charge  # Skyrmion topological charge
        self.alpha = gilbert_damping  # Gilbert damping parameter
        self.theta_SH = spin_hall_angle  # Spin Hall angle
        self.j_scale = current_density_scale
        self.gamma = gyromagnetic_ratio
        self.M_s = saturation_magnetization
        self.t = thickness

        # Derived physical constants
        self.hbar = 1.054571817e-34  # J·s
        self.e = 1.602176634e-19  # C

        # Gyrovector magnitude |G| = 4π|Q|
        self.G_mag = 4 * np.pi * abs(self.Q)

        # Action space: 2D current density (j_x, j_y) normalized to [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Observation space: [x, y, target_x, target_y, box_width, box_height, v_x, v_y, j_x, j_y]
        self.observation_space = gym.spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, -np.inf, -np.inf, -1, -1]),
            high=np.array(
                [
                    box_width,
                    box_height,
                    box_width,
                    box_height,
                    box_width,
                    box_height,
                    np.inf,
                    np.inf,
                    1,
                    1,
                ]
            ),
            dtype=np.float32,
        )

        # State variables
        self.position = np.zeros(2)  # [x, y] in μm
        self.velocity = np.zeros(2)  # [v_x, v_y] in μm/s
        self.target_position = np.zeros(2)  # [x_target, y_target] in μm
        self.current_action = np.zeros(2)  # Current applied action

        # Episode tracking
        self.step_count = 0
        self.trajectory = []

        # Rendering
        self.render_mode = render_mode
        self.screen = None
        self.clock = None
        self.screen_width = 800
        self.screen_height = 600

        if not dry:
            wandb.init(
                project="Skyrmion Box",
                name=f"Skyrmion Box",
                group=f"Skyrmion Box Tests",
                config={
                    "max_steps": self.max_steps,
                    "target_tolerance": self.target_tolerance,
                    "dt": self.dt,
                    "topological_charge": self.Q,
                    "gilbert_damping": self.alpha,
                    "spin_hall_angle": self.theta_SH,
                    "current_density_scale": self.j_scale,
                    "gyromagnetic_ratio": self.gamma,
                    "saturation_magnetization": self.M_s,
                    "thickness": self.t,
                    "gyrovector_magnitude": self.G_mag,
                    "dt": self.dt,
                },
                save_code=True,
                # settings=wandb.Settings(code_dir=os.path.abspath(__file__))
            )
            wandb.run.log_code(".", include_fn=lambda path: path == __file__)

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        # Random initial position (avoiding edges)
        margin = self.target_tolerance
        self.position = np.array(
            [
                self.np_random.uniform(margin, self.box_width - margin),
                self.np_random.uniform(margin, self.box_height - margin),
            ]
        )

        # Random target position (avoiding edges)
        self.target_position = np.array(
            [
                self.np_random.uniform(margin, self.box_width - margin),
                self.np_random.uniform(margin, self.box_height - margin),
            ]
        )

        # Ensure target is not too close to initial position
        while (
            np.linalg.norm(self.target_position - self.position)
            < 2 * self.target_tolerance
        ):
            self.target_position = np.array(
                [
                    self.np_random.uniform(margin, self.box_width - margin),
                    self.np_random.uniform(margin, self.box_height - margin),
                ]
            )

        # Initialize velocity and action
        self.velocity = np.zeros(2)
        self.current_action = np.zeros(2)

        # Reset episode tracking
        self.step_count = 0
        self.trajectory = [self.position.copy()]

        observation = self._get_observation()
        info = self._get_info()

        return observation

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one time step within the environment."""
        self.step_count += 1

        # Clip and store action
        action = np.clip(action, -1.0, 1.0)
        self.current_action = action.copy()

        # Convert normalized action to current density (A/m²)
        j = action * self.j_scale  # [j_x, j_y]

        # Solve Thiele's equation for velocity
        # G × v + α D · v + F = 0
        # Rearranging: v = (G × F - α D · F) / (G² + α² D²)

        # Force from spin transfer torque: F = (ℏ θ_SH j) / (2e M_s t)
        F = (self.hbar * self.theta_SH * j) / (2 * self.e * self.M_s * self.t)

        # For 2D motion, G × v = G_mag * [-v_y, v_x] (assuming Q < 0)
        # D · v = v (assuming isotropic dissipation)

        # Solve the system:
        # -G_mag * v_y + α * v_x = F_x
        #  G_mag * v_x + α * v_y = F_y

        # Matrix form: [α, -G_mag; G_mag, α] * [v_x; v_y] = [F_x; F_y]
        # A = np.array([[self.alpha, -self.G_mag], [self.G_mag, self.alpha]])

        # Solve for velocity
        det_A = self.alpha**2 + self.G_mag**2
        if det_A > 0:
            A_inv = (
                np.asarray([[self.alpha, self.G_mag], [-self.G_mag, self.alpha]])
                / det_A
            )
            self.velocity = A_inv @ F
        else:
            self.velocity = np.zeros(2)

        # Convert velocity from m/s to μm/s
        self.velocity *= 1e6

        # Update position using Euler integration
        self.position += self.velocity * self.dt  # Convert dt to appropriate scale

        # Store trajectory
        self.trajectory.append(self.position.copy())

        # Calculate reward and check termination
        reward = self._calculate_reward()
        terminated, truncated = self._check_termination()

        observation = self._get_observation()
        info = self._get_info()
        if not self.dry:
            wandb.log(
                {
                    "distance_to_target": info["distance_to_target"],
                    "velocity_magnitude": np.linalg.norm(self.velocity),
                    "current_action": self.current_action.squeeze(),
                    "position": self.position.tolist(),
                    "target_position": self.target_position.tolist(),
                }
            )
        return (
            observation,
            reward,
            terminated,
            info
            | {
                "TimeLimit.truncated": truncated,
                "is_success": terminated and not truncated,
                "steps": self.step_count,
            },
        )

    def _calculate_reward(self) -> float:
        """Calculate reward based on distance to target and other factors."""
        # Distance to target
        distance_to_target = np.linalg.norm(self.position - self.target_position)

        # Success reward
        if distance_to_target <= self.target_tolerance:
            return 100.0

        # Distance-based reward (closer is better)
        max_distance = np.sqrt(self.box_width**2 + self.box_height**2)
        distance_reward = -distance_to_target / max_distance

        # Penalty for being near edges
        edge_penalty = 0.0
        margin = 0.5
        if (
            self.position[0] < margin
            or self.position[0] > self.box_width - margin
            or self.position[1] < margin
            or self.position[1] > self.box_height - margin
        ):
            edge_penalty = -1.0

        # Small penalty for high current (energy efficiency)
        current_penalty = -0.01 * np.linalg.norm(self.current_action)

        # Time penalty (encourage faster completion)
        time_penalty = -0.01

        return distance_reward + edge_penalty + current_penalty + time_penalty

    def _check_termination(self) -> tuple[bool, bool]:
        """Check if episode should terminate."""
        # Success: reached target
        if (
            np.linalg.norm(self.position - self.target_position)
            <= self.target_tolerance
        ):
            print(f"Success: {self.position} -> {self.target_position}")
            return True, False
        pos_um = self.position
        # Failure: out of bounds
        if (
            pos_um[0] < 0
            or pos_um[0] > self.box_width
            or pos_um[1] < 0
            or pos_um[1] > self.box_height
        ):
            # print(f"Failure OOBOX: {pos_um}")
            return True, True

        # Truncation, Failure: max steps exceeded
        if self.step_count >= self.max_steps:
            # print(f"Failure MAX STEPS: {self.step_count} -> {self.max_steps}")
            return False, True

        return False, False

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        return np.array(
            [
                self.position[0],
                self.position[1],
                self.target_position[0],
                self.target_position[1],
                self.box_width,
                self.box_height,
                self.velocity[0],
                self.velocity[1],
                self.current_action[0],
                self.current_action[1],
            ],
            dtype=np.float32,
        )

    def _get_info(self) -> dict[str, Any]:
        """Get additional information."""
        return {
            "distance_to_target": np.linalg.norm(self.position - self.target_position),
            "target_position": self.target_position.copy(),
            "velocity_magnitude": np.linalg.norm(self.velocity),
            "step_count": self.step_count,
            "success": np.linalg.norm(self.position - self.target_position)
            <= self.target_tolerance,
        }

    def render(self, mode="rgb_array"):
        """Render the environment."""
        uuid_ = uuid.uuid4()
        path = f"skyrmion_box_plot_{uuid_}.gif"
        r = self.create_animation(path)
        if r is not None:
            wandb.log({"skyrmion_box_plot": wandb.Video(path)})
            os.remove(path)

    def close(self):
        """Clean up rendering resources."""
        if self.screen is not None:
            pygame.display.quit()
            pygame.quit()
            self.screen = None
            self.clock = None

    def get_physical_parameters(self) -> dict[str, float]:
        """Get the physical parameters of the environment."""
        return {
            "topological_charge": self.Q,
            "gilbert_damping": self.alpha,
            "spin_hall_angle": self.theta_SH,
            "current_density_scale": self.j_scale,
            "gyromagnetic_ratio": self.gamma,
            "saturation_magnetization": self.M_s,
            "thickness": self.t,
            "gyrovector_magnitude": self.G_mag,
            "dt": self.dt,
        }

    def set_physical_parameters(self, **kwargs):
        """Update physical parameters."""
        if "gilbert_damping" in kwargs:
            self.alpha = kwargs["gilbert_damping"]
        if "spin_hall_angle" in kwargs:
            self.theta_SH = kwargs["spin_hall_angle"]
        if "current_density_scale" in kwargs:
            self.j_scale = kwargs["current_density_scale"]
        if "topological_charge" in kwargs:
            self.Q = kwargs["topological_charge"]
            self.G_mag = 4 * np.pi * abs(self.Q)
        # Add other parameters as needed

    def create_animation(self, save_path: str | None = None) -> FuncAnimation:
        """Create an animation of the skyrmion trajectory."""
        if len(self.trajectory) < 2:
            # raise ValueError("Need at least 2 trajectory points to create animation")
            return None

        fig, ax = plt.subplots(figsize=(10, 8))

        # Setup plot
        ax.set_xlim(-0.5, self.box_width + 0.5)
        ax.set_ylim(-0.5, self.box_height + 0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("X (μm)")
        ax.set_ylabel("Y (μm)")
        ax.set_title("Skyrmion Motion Animation")

        # Draw box
        box = patches.Rectangle(
            (0, 0),
            self.box_width,
            self.box_height,
            linewidth=2,
            edgecolor="black",
            facecolor="none",
        )
        ax.add_patch(box)

        # Draw target
        target_circle = patches.Circle(
            self.target_position,
            self.target_tolerance,
            linewidth=2,
            edgecolor="green",
            facecolor="lightgreen",
            alpha=0.5,
        )
        ax.add_patch(target_circle)

        # Initialize animated elements
        (trajectory_line,) = ax.plot([], [], "lightgray", linewidth=1, alpha=0.7)
        skyrmion_circle = patches.Circle(
            (0, 0), 0.2, linewidth=2, edgecolor="red", facecolor="red"
        )
        ax.add_patch(skyrmion_circle)

        def animate(frame):
            # Update trajectory
            if frame > 0:
                traj = np.array(self.trajectory[: frame + 1])
                trajectory_line.set_data(traj[:, 0], traj[:, 1])

            # Update skyrmion position
            pos = self.trajectory[frame]
            skyrmion_circle.center = (pos[0], pos[1])

            return trajectory_line, skyrmion_circle

        anim = FuncAnimation(
            fig,
            animate,
            frames=len(self.trajectory),
            interval=50,
            blit=True,
            repeat=True,
        )

        if save_path:
            anim.save(save_path, writer="pillow", fps=20)
        # close the figure
        plt.close()
        return anim


# Example usage and testing
if __name__ == "__main__":
    # Create environment
    env = SkyrmionBoxEnv(
        box_width=5.0,
        box_height=5.0,
        max_steps=500,
        gilbert_damping=0.1,
        spin_hall_angle=0.15,
        dry=True,
    )
    import os

    os.environ["WANDB_MODE"] = "offline"

    # Test the environment
    obs = env.reset()
    print(f"Initial observation: {obs}")
    print(f"Physical parameters: {env.get_physical_parameters()}")

    # Run a few steps with random actions
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, info = env.step(action)

        if step % 10 == 0:
            print(
                f"Step {step}: Reward={reward:.3f}, Distance={info['distance_to_target']:.3f}"
            )

        # env.render()

        if terminated:
            print(f"Episode ended at step {step}")
            print(f"Success: {info['success']}")
            break

    env.close()

from __future__ import annotations

import os
import uuid
from typing import Any, Literal

import gym
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

try:
    from env_utils import normalise_observation_unit
except ModuleNotFoundError:
    from envs.env_utils import normalise_observation_unit

from matplotlib.animation import FuncAnimation

import wandb


def create_skyrmion_animation(
    trajectory: list[np.ndarray],
    target_position: np.ndarray,
    target_tolerance: float,
    box_width: float,
    box_height: float,
    terminal_reason: str = "",
    save_path: str | None = None,
    trace: bool = False,
    defect_sites: list[tuple[float, float, float, float]] | None = None,
    skyrmion_radius: float = 0.2,
) -> FuncAnimation | None:
    """
    Create an animation of the skyrmion trajectory.

    Args:
        trajectory: List of position arrays [x, y] representing the skyrmion path
        target_position: Target position [x, y]
        target_tolerance: Tolerance radius for the target
        box_width: Width of the simulation box
        box_height: Height of the simulation box
        terminal_reason: Reason for episode termination (for title)
        save_path: Optional path to save the animation
        trace: Whether to print debug information
        defect_sites: List of defect tuples (magnitude, x, y, radius)

    Returns:
        FuncAnimation object or None if creation fails
    """
    if len(trajectory) < 3 or terminal_reason == "":
        if trace:
            print(
                f"Cannot create animation: [R:{terminal_reason}][T:{len(trajectory)}]"
            )
        return None

    try:
        # assert that all elements of trajectory are inside the box, apart from the last one
        for i, pos in enumerate(trajectory[:-1]):
            assert (
                pos[0] > 0 and pos[0] < box_width and pos[1] > 0 and pos[1] < box_height
            ), f"Position {pos} is outside the box at step {i}/{len(trajectory)-1}"

        # Set non-interactive backend to prevent hanging
        import matplotlib

        matplotlib.use("Agg")

        fig, ax = plt.subplots(figsize=(10, 8))

        # Setup plot
        ax.set_xlim(-0.5, box_width + 0.5)
        ax.set_ylim(-0.5, box_height + 0.5)
        ax.set_aspect("equal")
        ax.set_xlabel("X (μm)")
        ax.set_ylabel("Y (μm)")
        ax.set_title(f"{terminal_reason} - Step 0/{len(trajectory)-1}")

        # Draw box
        box = patches.Rectangle(
            (0, 0),
            box_width,
            box_height,
            linewidth=2,
            edgecolor="black",
            facecolor="none",
        )
        ax.add_patch(box)

        # Draw defects if they exist
        if defect_sites:
            for defect in defect_sites:
                magnitude, x, y, radius = defect

                # Use visual radius similar to interactive game
                visual_radius = radius
                # Color based on magnitude - attractive (blue) vs repulsive (orange)
                if magnitude > 0:
                    color = "orange"
                    alpha = 0.6
                    edge_color = "darkorange"
                else:
                    color = "lightblue"
                    alpha = 0.6
                    edge_color = "darkblue"

                defect_circle = patches.Circle(
                    (x, y),
                    visual_radius,
                    linewidth=1,
                    edgecolor=edge_color,
                    facecolor=color,
                    alpha=alpha,
                )
                ax.add_patch(defect_circle)

        # Draw target
        target_circle = patches.Circle(
            target_position,
            target_tolerance,
            linewidth=2,
            edgecolor="green",
            facecolor="lightgreen",
            alpha=0.5,
        )
        ax.add_patch(target_circle)

        # Initialize animated elements
        (trajectory_line,) = ax.plot([], [], "lightgray", linewidth=1, alpha=0.7)
        skyrmion_circle = patches.Circle(
            (0, 0), skyrmion_radius, linewidth=2, edgecolor="red", facecolor="red"
        )
        ax.add_patch(skyrmion_circle)

        def animate(frame):
            # Update title with current step
            ax.set_title(f"{terminal_reason} - Step {frame}/{len(trajectory)-1}")

            # Update trajectory
            if frame > 0:
                traj = np.array(trajectory[: frame + 1])
                trajectory_line.set_data(traj[:, 0], traj[:, 1])

            # Update skyrmion position
            pos = trajectory[frame]
            skyrmion_circle.center = (pos[0], pos[1])

            return trajectory_line, skyrmion_circle

        anim = FuncAnimation(
            fig,
            animate,
            frames=len(trajectory),
            interval=50,
            blit=False,  # Changed to False since we're updating the title
            repeat=False,
        )

        if save_path:
            print(f"Saving animation to {save_path}")
            anim.save(save_path, writer="pillow", fps=4)
        # close the figure
        plt.close()

        return anim

    except Exception as e:
        print(f"Warning: Animation creation failed: {e}")
        return None
    finally:
        plt.close("all")  # Ensure all figures are closed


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
        no_defects: int = 0,
        skyrmion_radius: float = 0.2,  # μm
        dry: bool = False,
        include_defect_features: bool = False,
        integration_method: Literal["euler", "rk4"] = "rk4",  # "euler" or "rk4"
    ):
        super().__init__()
        self.dry = dry
        self.integration_method = integration_method
        # Environment parameters
        self.box_width = box_width
        self.box_height = box_height
        self.max_steps = max_steps
        self.target_tolerance = target_tolerance
        self.dt = dt
        self.no_defects = no_defects
        self.defect_sites = []
        # Physical parameters
        self.Q = topological_charge  # Skyrmion topological charge
        self.alpha = gilbert_damping  # Gilbert damping parameter
        self.theta_SH = spin_hall_angle  # Spin Hall angle
        self.j_scale = current_density_scale
        self.gamma = gyromagnetic_ratio
        self.M_s = saturation_magnetization
        self.t = thickness
        self.skyrmion_radius = skyrmion_radius
        # Derived physical constants
        self.hbar = 1.054571817e-34  # J·s
        self.e = 1.602176634e-19  # C

        # Gyrovector magnitude |G| = 4π|Q|
        self.G_mag = 4 * np.pi * abs(self.Q)

        # Action space: 2D current density (j_x, j_y) normalized to [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )
        # THIS HAS TO BE IN ORDER OF THE OBSERVATION SPACE
        self.observation_bounds = {
            "x": {"min": 0, "max": box_width},
            "y": {"min": 0, "max": box_height},
            "target_x": {"min": 0, "max": box_width},
            "target_y": {"min": 0, "max": box_height},
            "box_width": {"min": 0, "max": box_width},
            "box_height": {"min": 0, "max": box_height},
            "v_x": {"min": -1e6 * box_width, "max": 1e6 * box_width},
            "v_y": {"min": -1e6 * box_height, "max": 1e6 * box_height},
            "j_direction": {"min": -1, "max": 1},
            "j_scale": {"min": -1, "max": 1},
        }
        self.min_defect_radius = 0.3
        self.max_defect_radius = box_width // 5
        additional_defect_features = 3
        self.max_defect_in_observation = 3
        self.include_defect_features = include_defect_features

        total_defect_features = (
            additional_defect_features
            * min(self.max_defect_in_observation, self.no_defects)
            if self.include_defect_features and self.no_defects > 0
            else 0
        )
        # Observation space: [x, y, target_x, target_y, box_width, box_height, v_x, v_y, j_x, j_y, *defect_features]
        self.observation_space = gym.spaces.Box(
            low=np.array([-1] * (len(self.observation_bounds) + total_defect_features)),
            high=np.array([1] * (len(self.observation_bounds) + total_defect_features)),
            dtype=np.float32,
        )
        if self.no_defects > 0 and self.include_defect_features:
            self.observation_bounds["defect_positions_x"] = {
                "min": 0,
                "max": box_width,
            }
            self.observation_bounds["defect_positions_y"] = {
                "min": 0,
                "max": box_height,
            }
            self.observation_bounds["defect_positions_radius"] = {
                "min": self.min_defect_radius,
                "max": self.max_defect_radius,
            }
        self.terminal_reason: str = ""
        # State variables
        self.position = np.zeros(2)  # [x, y] in μm
        self.velocity = np.zeros(2)  # [v_x, v_y] in μm/s
        self.target_position = np.zeros(2)  # [x_target, y_target] in μm
        self.current_action = np.zeros(2)  # Current applied action
        self.init_position = np.zeros(2)  # [x, y] in μm
        # Episode tracking
        self.step_count = 0
        self.trajectory = []
        self.is_success = False
        if not dry:
            wandb.init(
                project="Skyrmion Box",
                name="Skyrmion Box",
                group="Skyrmion Box Tests",
                config={
                    "max_steps": self.max_steps,
                    "target_tolerance": self.target_tolerance,
                    "Q": self.Q,
                    "alpha": self.alpha,
                    "spin_hall_angle": self.theta_SH,
                    "j_scale": self.j_scale,
                    "gamma": self.gamma,
                    "Ms": self.M_s,
                    "thickness": self.t,
                    "gyrovector_magnitude": self.G_mag,
                    "dt": self.dt,
                    "integration_method": self.integration_method,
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
        self.position = np.asarray(
            [
                self.np_random.uniform(margin, self.box_width - margin),
                self.np_random.uniform(margin, self.box_height - margin),
            ]
        )
        self.init_position = self.position.copy()
        # Random target position (avoiding edges)
        max_attempts = 100  # Add safety limit
        attempts = 0
        while attempts < max_attempts:
            self.target_position = np.asarray(
                [
                    self.np_random.uniform(margin, self.box_width - margin),
                    self.np_random.uniform(margin, self.box_height - margin),
                ]
            )

            if (
                np.linalg.norm(self.target_position - self.position)
                >= 2 * self.target_tolerance
            ):
                break
            attempts += 1

        if attempts >= max_attempts:
            # Fallback: place target at opposite corner
            print("\tFallback: placing target at opposite corner")
            self.target_position = np.asarray(
                [
                    (
                        self.box_width - margin
                        if self.position[0] < self.box_width / 2
                        else margin
                    ),
                    (
                        self.box_height - margin
                        if self.position[1] < self.box_height / 2
                        else margin
                    ),
                ]
            )

        if self.no_defects > 0:
            self.defect_sites = []
            # Define radii for collision detection

            for _ in range(self.no_defects):
                max_defect_attempts = 100
                defect_attempts = 0

                while defect_attempts < max_defect_attempts:
                    defect_x = self.np_random.uniform(margin, self.box_width - margin)
                    defect_y = self.np_random.uniform(margin, self.box_height - margin)
                    defect_pos = np.asarray([defect_x, defect_y])
                    defect_radius = self.np_random.uniform(
                        self.min_defect_radius, self.max_defect_radius
                    )

                    # Check distance from initial position (skyrmion center to defect center)
                    distance_from_source = np.linalg.norm(defect_pos - self.position)
                    min_distance_from_source = (
                        self.skyrmion_radius + defect_radius + 0.1
                    )  # Add small buffer

                    # Check distance from target (target center to defect center)
                    distance_from_target = np.linalg.norm(
                        defect_pos - self.target_position
                    )
                    min_distance_from_target = (
                        self.target_tolerance + defect_radius + 0.1
                    )  # Add small buffer

                    # Check distance from other defects to avoid overlapping defects
                    valid_placement = True
                    for existing_defect in self.defect_sites:
                        existing_x, existing_y, existing_radius = (
                            existing_defect[1],
                            existing_defect[2],
                            existing_defect[3],
                        )
                        distance_from_existing = np.linalg.norm(
                            defect_pos - np.asarray([existing_x, existing_y])
                        )
                        min_distance_from_existing = (
                            defect_radius + existing_radius + 0.1
                        )  # Add small buffer

                        if distance_from_existing < min_distance_from_existing:
                            valid_placement = False
                            break

                    if (
                        distance_from_source >= min_distance_from_source
                        and distance_from_target >= min_distance_from_target
                        and valid_placement
                    ):
                        self.defect_sites.append(
                            # MAG, X, Y, RADIUS
                            (
                                -np.random.uniform(1e-3, 1e-2),
                                defect_x,
                                defect_y,
                                defect_radius,
                            )
                        )
                        break

                    defect_attempts += 1

                # If we couldn't place a defect after max attempts, skip it
                if defect_attempts >= max_defect_attempts:
                    print(
                        f"Warning: Could not place defect {len(self.defect_sites)+1} "
                        f"after {max_defect_attempts} attempts"
                    )

        # Initialize velocity and action
        self.velocity = np.zeros(2)
        self.current_action = np.zeros(2)

        # Reset episode tracking
        self.step_count = 0
        self.trajectory = [self.position.copy()]
        self.terminal_reason = ""
        observation = self._get_observation()
        return observation

    def _compute_velocity(self, position: np.ndarray, action: np.ndarray) -> np.ndarray:
        """
        Compute velocity from position and action using Thiele's equation.

        Args:
            position: Current position [x, y] in μm
            action: Current action [j_x, j_y] normalized to [-1, 1]

        Returns:
            velocity: Velocity [v_x, v_y] in μm/s
        """
        # Convert normalized action to current density (A/m²)
        j_direction, j_val = action
        # j = action * self.j_scale  # [j_x, j_y]
        j_components = [0, 0]
        if j_direction > 0.5:
            j_components = [j_val, 0]
        elif j_direction < 0:
            j_components = [0, j_val]
        j = np.asarray(j_components) * self.j_scale

        # Force from spin orbit torque: F = (ℏ θ_SH j) / (2e M_s t)
        F = (self.hbar * self.theta_SH * j) / (2 * self.e * self.M_s * self.t)

        # Add conservative forces from defects
        F_cons_vec = self._compute_defect_forces(position)

        F_tot = F + F_cons_vec

        # Solve Thiele's equation: G × v + α D · v + F = 0
        # For 2D: -G_mag * v_y + α * v_x = F_x
        #          G_mag * v_x + α * v_y = F_y
        # Matrix form: [α, -G_mag; G_mag, α] * [v_x; v_y] = [F_x; F_y]

        det_A = self.alpha**2 + self.G_mag**2
        if det_A > 1e-12:  # Add minimum threshold
            A_inv = (
                np.asarray([[self.alpha, self.G_mag], [-self.G_mag, self.alpha]])
                / det_A
            )
            velocity = A_inv @ F_tot

            # Add velocity limits to prevent numerical issues
            max_velocity = 1e6  # μm/s
            velocity_magnitude = np.linalg.norm(velocity)
            if velocity_magnitude > max_velocity:
                velocity = velocity / velocity_magnitude * max_velocity
        else:
            velocity = np.zeros(2)

        # Convert velocity from m/s to μm/s
        velocity *= 1e6

        return velocity

    def _compute_defect_forces(self, position: np.ndarray) -> np.ndarray:
        """Compute forces from defects with improved model."""
        F_defects = np.zeros(2)

        for defect_mag, defect_x, defect_y, defect_radius in self.defect_sites:
            defect_pos = np.array([defect_x, defect_y])
            r_vec = position - defect_pos
            r_mag = np.linalg.norm(r_vec)

            if r_mag < 1e-10:  # Avoid division by zero
                continue

            r_hat = r_vec / r_mag

            # Improved force model with better physics
            # Exponential decay with distance-dependent strength
            decay_factor = np.exp(-r_mag / defect_radius)

            # Force magnitude (repulsive if defect_mag > 0, attractive if < 0)
            force_magnitude = defect_mag * decay_factor / (r_mag + 1e-10)

            # Add short-range repulsion to prevent overlap
            if r_mag < defect_radius + self.skyrmion_radius:
                overlap = (defect_radius + self.skyrmion_radius) - r_mag
                repulsion = (
                    1e-2 * overlap / (r_mag + 1e-10)
                )  # Strong short-range repulsion
                force_magnitude += repulsion

            F_defects += force_magnitude * r_hat

        return F_defects

    def _rk4_step(
        self, position: np.ndarray, action: np.ndarray, dt: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Perform one RK4 integration step.

        Args:
            position: Current position [x, y] in μm
            action: Current action [j_x, j_y] normalized to [-1, 1]
            dt: Time step in seconds

        Returns:
            new_position: Updated position [x, y] in μm
            velocity: Final velocity [v_x, v_y] in μm/s
        """
        # RK4 for dx/dt = v(x, action)
        # k1 = f(x, t) = v(x, action)
        k1 = self._compute_velocity(position, action)

        # k2 = f(x + k1*dt/2, t + dt/2) = v(x + k1*dt/2, action)
        k2 = self._compute_velocity(position + k1 * dt / 2, action)

        # k3 = f(x + k2*dt/2, t + dt/2) = v(x + k2*dt/2, action)
        k3 = self._compute_velocity(position + k2 * dt / 2, action)

        # k4 = f(x + k3*dt, t + dt) = v(x + k3*dt, action)
        k4 = self._compute_velocity(position + k3 * dt, action)

        # Combine: x_new = x + (k1 + 2*k2 + 2*k3 + k4) * dt / 6
        new_position = position + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6

        # Use final velocity for reporting
        final_velocity = self._compute_velocity(new_position, action)

        return new_position, final_velocity

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one time step within the environment."""
        self.step_count += 1

        # Clip and store action
        action = np.clip(action, -1.0, 1.0)
        self.current_action = action.copy()

        # Update position using selected integration method
        if self.integration_method == "rk4":
            self.position, self.velocity = self._rk4_step(
                self.position, action, self.dt
            )
        else:  # euler
            self.velocity = self._compute_velocity(self.position, action)
            self.position += self.velocity * self.dt

        # Store trajectory
        self.trajectory.append(self.position.copy())

        # Calculate reward and check termination
        reward = self._calculate_reward()
        done, truncated = self._check_termination()
        if done and truncated:
            reward -= 100.0  # penalty for failure
        observation = self._get_observation()
        info = self._get_info()
        if not self.dry:
            wandb.log(
                {
                    "distance_to_target": info["distance_to_target"],
                    "velocity_magnitude": np.linalg.norm(self.velocity),
                    "j_direction": self.current_action[0],
                    "j_scale": self.current_action[1],
                    "j_mag": np.linalg.norm(self.current_action),
                }
            )
        info = info | {
            "TimeLimit.truncated": truncated,
            "is_success": done and not truncated,
            "steps": self.step_count,
            "terminal_reason": self.terminal_reason,
        }
        if done:
            info["initial_position"] = self.init_position
            info["trajectory"] = self.trajectory
            info["defects"] = self.defect_sites

        return observation, reward, done, info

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

        # Small penalty for high current (energy efficiency) -- only on jscale, not direction
        current_penalty = -0.01 * self.current_action[1] ** 2

        # Time penalty (encourage faster completion)
        time_penalty = -0.01

        return distance_reward + edge_penalty + current_penalty + time_penalty

    def _check_termination(self) -> tuple[bool, bool]:
        """Check if episode should terminate."""
        # Success: reached target
        done, truncated = False, False
        self.is_success = False
        if (
            np.linalg.norm(self.position - self.target_position)
            <= self.target_tolerance
        ):
            # print(f"Success: {self.position} -> {self.target_position}")
            self.is_success = True
            self.terminal_reason = "success"
            done, truncated = True, False
        # Failure: out of bounds
        if (
            self.position[0] < 0
            or self.position[0] > self.box_width
            or self.position[1] < 0
            or self.position[1] > self.box_height
        ):
            # print(f"Failure OOBOX: {pos_um}")
            self.terminal_reason = "out_of_bounds"
            done, truncated = True, True
            return done, truncated
        # Truncation, Failure: max steps exceeded
        if self.step_count >= self.max_steps:
            # print(f"Failure MAX STEPS: {self.step_count} -> {self.max_steps}")
            self.terminal_reason = "max_steps"
            done, truncated = True, True
            return done, truncated

        for (
            _,
            defect_site_x,
            defect_site_y,
            defect_site_radius,
        ) in self.defect_sites:
            if np.linalg.norm(
                self.position - np.asarray([defect_site_x, defect_site_y])
            ) <= (defect_site_radius + self.skyrmion_radius):
                self.terminal_reason = "defect"
                done, truncated = True, True
                return done, truncated

        return done, truncated

    def _get_observation(self) -> np.ndarray:
        """Get current observation."""
        obs_keys = list(self.observation_bounds.keys())
        raw_observation = np.asarray(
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
        normalised_observation = np.asarray(
            [
                normalise_observation_unit(
                    raw_observation[i], obs_keys[i], self.observation_bounds
                )
                for i in range(len(raw_observation))
            ]
        )
        if self.include_defect_features:
            raw_defect_obs, normalised_defect_obs = self._get_defect_observations()
            normalised_observation = np.concatenate(
                [normalised_observation, normalised_defect_obs]
            )
            raw_observation = np.concatenate([raw_observation, raw_defect_obs])

        return normalised_observation

    def _get_defect_observations(self) -> np.ndarray:
        """Get observations related to nearby defects."""
        raw_defect_obs, normalised_defect_obs = [], []

        # Option A: Nearest N defects
        if self.defect_sites:
            distances = []
            for defect in self.defect_sites:
                _, x, y, radius = defect
                dist = np.linalg.norm(self.position - np.array([x, y]))
                distances.append((dist, defect))

            # Sort by distance and take nearest 3
            distances.sort(key=lambda x: x[0])
            for i in range(min(3, len(distances))):
                dist, (_, x, y, radius) = distances[i]
                # Relative position and properties
                # rel_x = (
                #     x - self.position[0]
                # )  # / self.box_width # -- maybe use relative?
                # rel_y = (
                #     y - self.position[1]
                # )  # / self.box_height # -- maybe use relative?
                defect_obs_ = [x, y, radius]
                raw_defect_obs.extend(defect_obs_)
                normalised_defect_obs.extend(
                    [
                        normalise_observation_unit(
                            defect_obs_[0],
                            "defect_positions_x",
                            self.observation_bounds,
                        ),
                        normalise_observation_unit(
                            defect_obs_[1],
                            "defect_positions_y",
                            self.observation_bounds,
                        ),
                        normalise_observation_unit(
                            defect_obs_[2],
                            "defect_positions_radius",
                            self.observation_bounds,
                        ),
                    ]
                )

            # Pad if fewer than 3 defects
            while (
                len(raw_defect_obs) < self.max_defect_in_observation * 3
            ):  # 3 defects * 3 features each
                raw_defect_obs.extend([0, 0, 0, 0])  # Dummy defect at max distance
                normalised_defect_obs.extend(
                    [0, 0, 0, 0]
                )  # Dummy defect at max distance

        return raw_defect_obs, normalised_defect_obs

    def _get_info(self) -> dict[str, Any]:
        """Get additional information."""
        return {
            "distance_to_target": np.linalg.norm(self.position - self.target_position),
            "target_position": self.target_position.copy(),
            "target_tolerance": self.target_tolerance,
            "box_width": self.box_width,
            "box_height": self.box_height,
            "velocity_magnitude": np.linalg.norm(self.velocity),
            "step_count": self.step_count,
            "success": np.linalg.norm(self.position - self.target_position)
            <= self.target_tolerance,
        }

    def render(self, mode="rgb_array"):
        """Render the environment."""
        uuid_ = uuid.uuid4()
        path = f"skyrmion_box_plot_{uuid_}.gif"
        r = self.create_animation(path, trace=True)
        if r is not None:
            wandb.log({"skyrmion_box_plot": wandb.Video(path)})
            os.remove(path)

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
            "integration_method": self.integration_method,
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
        if "integration_method" in kwargs:
            self.integration_method = kwargs["integration_method"]
        # Add other parameters as needed

    def create_animation(
        self, save_path: str | None = None, trace: bool = False
    ) -> FuncAnimation | None:
        """Create an animation of the skyrmion trajectory."""
        return create_skyrmion_animation(
            trajectory=self.trajectory,
            target_position=self.target_position,
            target_tolerance=self.target_tolerance,
            box_width=self.box_width,
            box_height=self.box_height,
            terminal_reason=self.terminal_reason,
            save_path=save_path,
            trace=trace,
            defect_sites=self.defect_sites,
        )

    def _calculate_pathfinding_reward(self) -> float:
        """Reward for intelligent pathfinding around defects."""
        if not self.defect_sites:
            return 0.0

        # Calculate if current position is on a "good" path
        # This could use A* or potential field methods

        # Simple version: reward for maintaining distance from defects
        # while still progressing toward target
        min_defect_distance = float("inf")
        for _, defect_x, defect_y, defect_radius in self.defect_sites:
            dist = np.linalg.norm(self.position - np.array([defect_x, defect_y]))
            safe_distance = defect_radius + self.skyrmion_radius + 0.3
            min_defect_distance = min(min_defect_distance, dist / safe_distance)

        # Reward for maintaining safe distance (but not too far)
        if min_defect_distance > 1.0:  # Safe
            distance_reward = min(
                2.0, min_defect_distance - 1.0
            )  # Bonus for being safe
        else:  # Too close
            distance_reward = -5.0 * (
                1.0 - min_defect_distance
            )  # Penalty for being close

        return distance_reward


# Example usage and testing
if __name__ == "__main__":
    # Create environment with RK4 integration
    env = SkyrmionBoxEnv(
        box_width=5.0,
        box_height=5.0,
        max_steps=500,
        gilbert_damping=0.1,
        spin_hall_angle=0.15,
        dry=True,
        integration_method="rk4",  # Use RK4 integration
    )

    os.environ["WANDB_MODE"] = "offline"

    # Test the environment
    obs = env.reset()
    print(f"Initial observation: {obs}")
    print(f"Physical parameters: {env.get_physical_parameters()}")

    # Run a few steps with random actions
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, done, info = env.step(action)

        if step % 10 == 0:
            print(
                f"Step {step}: Reward={reward:.3f}, Distance={info['distance_to_target']:.3f}"
            )

        # env.render()

        if done:
            print(f"Episode ended at step {step}")
            print(f"Success: {info['success']}")
            break

    env.close()

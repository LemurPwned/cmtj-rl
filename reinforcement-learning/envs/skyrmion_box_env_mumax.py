from __future__ import annotations

import copy
import os
import shutil
import textwrap
import time
import uuid
from typing import Any

import gym
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

try:
    from env_utils import normalise_observation_unit
except ModuleNotFoundError:
    from envs.env_utils import normalise_observation_unit

import wandb

"""
Units of position

- position --> grid 2 cells , [0, universe_side]

"""


def _grid_from_position(position: np.ndarray, cell_size: float) -> tuple[int, int]:
    x, y = position

    # Reverse the conversion from _position_from_fields
    # Original: x = (x_indices * cell_size) + cell_size / 2
    # Inverse: x_indices = (x - cell_size / 2) / cell_size
    x_indices = int((x - cell_size / 2) / cell_size)
    y_indices = int((y - cell_size / 2) / cell_size)

    return x_indices, y_indices


def _position_from_fields(fields, cell_size):
    keys = list(fields.keys())
    assert len(keys) == 1, f"Expected 1 key, got {keys}"
    key = keys[0]
    mz = fields[key][2, 0, ...]
    x_indices, y_indices = np.unravel_index(np.argmax(mz), mz.shape)
    x, y = (
        (x_indices * cell_size) + cell_size / 2,
        (y_indices * cell_size) + cell_size / 2,
    )
    return np.array([x, y])


def from_fields_and_trajectory(
    mz_frames: np.ndarray,
    trajectory: list[tuple[float, float]],
    save_path=None,
    interval=300,
    figsize=(10, 8),
    target_position: tuple[float, float] = None,
    cell_size: float = 2e-9,
    reason: str = "",
):
    """
    Create an animation of the skyrmion mz component evolution

    Parameters:
    -----------
    fields : dict
        Dictionary containing the magnetization field data from mumax3
    save_path : str, optional
        Path to save the animation (e.g., 'skyrmion_animation.gif')
    interval : int
        Delay between frames in milliseconds
    figsize : tuple
        Figure size for the animation
    """
    # Set up the figure and axis
    fig, ax = plt.subplots(figsize=figsize)

    # Create the initial image
    im = ax.imshow(
        mz_frames[0].T,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        origin="lower",
        # extent=[0, 128, 0, 128],
        animated=True,
    )

    grid_height, grid_width = mz_frames[0].shape

    # Draw border one cell away from edges
    border_margin = 1  # One cell size away from edge
    border_x_min = border_margin
    border_x_max = grid_width - border_margin - 1
    border_y_min = border_margin
    border_y_max = grid_height - border_margin - 1

    # Draw the border rectangle
    from matplotlib.patches import Rectangle

    border_rect = Rectangle(
        (border_x_min, border_y_min),
        border_x_max - border_x_min,
        border_y_max - border_y_min,
        linewidth=2,
        edgecolor="red",
        facecolor="none",
        alpha=0.8,
    )
    ax.add_patch(border_rect)

    if target_position is not None:
        grid_x, grid_y = _grid_from_position(target_position, cell_size)
        target_position = [grid_x, grid_y]
    trajectory = np.asarray([_grid_from_position(t, cell_size) for t in trajectory])
    # print(trajectory)
    ax.scatter(
        trajectory[:, 0],
        trajectory[:, 1],
        c="yellow",
        marker="o",
        s=100,
        alpha=0.5,
    )
    if target_position is not None:
        ax.scatter(
            target_position[0],
            target_position[1],
            c="green",
            marker="o",
            s=300,
        )
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    title = f"Reason: {reason}"
    if target_position is not None:
        title += f"\nTarget: {target_position}"
    if trajectory is not None:
        start_position = trajectory[0]
        title += f"\nStart: ({start_position})"
    ax.set_title(title)

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("mz")

    # Add text for time step
    time_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Animation function
    def animate(frame):
        mz = mz_frames[frame]
        im.set_array(mz.T)
        time_text.set_text(f"Time step: {frame}")
        return [im, time_text]

    # Create animation
    anim = animation.FuncAnimation(
        fig, animate, frames=len(mz_frames), interval=interval, blit=True, repeat=True
    )

    # Save animation if path provided
    if save_path:
        print(f"Saving animation to {save_path}...")
        if save_path.endswith(".gif"):
            anim.save(save_path, writer="pillow", fps=1000 / interval)
        elif save_path.endswith(".mp4"):
            anim.save(save_path, writer="ffmpeg", fps=1000 / interval)
        else:
            print("Unsupported format. Use .gif or .mp4")
        print("Animation saved!")

    plt.show()
    return anim


def read_mumax3_ovffiles(outputdir):
    """Load all ovffiles in outputdir into a dictionary of numpy arrays
    with the ovffilename (without extension) as key"""

    from glob import glob
    from os import path
    from subprocess import PIPE, STDOUT, run

    from numpy import load

    # convert all ovf files in the output directory to numpy files
    p = run(
        ["mumax3-convert", "-numpy", outputdir + "/*.ovf"], stdout=PIPE, stderr=STDOUT
    )
    if p.returncode != 0:
        print(p.stdout.decode("UTF-8"))

    # read the numpy files (the converted ovf files)
    fields = {}

    for npyfile in glob(outputdir + "/*.npy"):
        key = path.splitext(path.basename(npyfile))[0]
        if not key.startswith("m"):
            continue
        fields[key] = load(npyfile)
    # print(outputdir, os.listdir(outputdir), len(fields))
    return fields


def read_mumax3_table(filename):
    """Puts the mumax3 output table in a pandas dataframe"""

    from pandas import read_table

    table = read_table(filename)
    table.columns = " ".join(table.columns).split()[1::2]

    return table


def run_mumax3(script, name, verbose=False):
    """Executes a mumax3 script and convert ovf files to numpy files

    Parameters
    ----------
      script:  string containing the mumax3 input script
      name:    name of the simulation (this will be the name of the script and output dir)
      verbose: print stdout of mumax3 when it is finished
    """

    from subprocess import PIPE, STDOUT, run

    scriptfile = name + ".txt"
    outputdir = name + ".out"

    # write the input script in scriptfile
    with open(scriptfile, "w") as f:
        f.write(script)

    # call mumax3 to execute this script
    p = run(["mumax3", "-f", scriptfile], stdout=PIPE, stderr=STDOUT)
    if verbose or p.returncode != 0:
        print(p.stdout.decode("UTF-8"))

    # if path.exists(outputdir + "/table.txt"):
    #     table = read_mumax3_table(outputdir + "/table.txt")
    # else:
    #     table = None

    fields = read_mumax3_ovffiles(outputdir)

    return fields


class SkyrmionBoxEnvMicormag(gym.Env):
    """
    Gym environment for skyrmion motion using mumax3 micromagnetic simulation.

    The skyrmion is simulated using mumax3 and controlled by applied current.
    Observations are extracted from magnetization images rather than analytical positions.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        max_steps: int = 300,
        target_tolerance: float = 5e-9,
        # Mumax3 parameters
        # Material parameters (updated to match example)
        saturation_magnetization: float = 580e3,  # A/m
        exchange_constant: float = 15e-12,  # J/m
        dmi_constant: float = 3.0e-3,  # J/m²
        gilbert_damping: float = 0.1,
        uniaxial_anisotropy: float = 0.8e6,  # J/m³
        current_density_scale: float = 2e11,  # A/m²
        # Environment parameters
        no_defects: int = 0,
        time_step: float = 0.3e-9,
        grid_size: int = 64,
        cell_size: float = 2e-9,
        dry: bool = False,
    ):
        super().__init__()
        self.dry = dry

        # Environment parameters

        self.max_steps = max_steps
        self.target_tolerance = target_tolerance
        self.no_defects = no_defects
        self.defect_sites = []

        # Material parameters
        self.M_s = saturation_magnetization
        self.A_ex = exchange_constant
        self.D = dmi_constant
        self.alpha = gilbert_damping
        self.Ku1 = uniaxial_anisotropy
        self.j_scale = current_density_scale

        self.step_time = time_step
        self.grid_size = grid_size
        self.cell_size = cell_size
        self.grid_params = textwrap.dedent(
            f"""
        SetGridSize({self.grid_size}, {self.grid_size}, 1)
        SetCellSize({self.cell_size}, {self.cell_size}, 1e-9)
        setpbc(4, 4, 0)
        """
        )
        self.universe_side = self.grid_size * self.cell_size
        self.material_params = textwrap.dedent(
            f"""
        Msat = {self.M_s}
        Aex = {self.A_ex}
        Dind = {self.D}
        Ku1 = {self.Ku1}
        AnisU = vector(0, 0, 1)
        alpha = {self.alpha}
        """
        )
        self.starting_position = np.array([0, 0])

        # Action space: 2D current density (j_x, j_y) normalized to [-1, 1]
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(2,), dtype=np.float32
        )

        # Original flattened observation space
        self.observation_bounds = {
            "position_x": {
                "min": 0,
                "max": self.universe_side,
            },
            "position_y": {
                "min": 0,
                "max": self.universe_side,
            },
            "target_x": {
                "min": 0,
                "max": self.universe_side,
            },
            "target_y": {
                "min": 0,
                "max": self.universe_side,
            },
            "direction": {
                "min": -1,
                "max": 1,
            },
            "current": {
                "min": -1,
                "max": 1,
            },
        }
        self.observation_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(len(self.observation_bounds),), dtype=np.float32
        )

        # State variables
        self.position = np.zeros(2)
        self.target_position = np.zeros(2)
        self.current_action = np.zeros(2)
        self.mz_data = None

        # Episode tracking
        self.step_count = 0
        self.trajectory = []
        self.mz_frames = []
        self.terminal_reason = ""
        self.is_success = False

        # Add state file tracking
        self.current_state_file = "m_initial.ovf"

        if not dry:
            wandb.init(
                project="Skyrmion Box Mumax",
                name="Skyrmion Box Mumax",
                group="Skyrmion Box Mumax Tests",
                config={
                    "max_steps": self.max_steps,
                    "target_tolerance": self.target_tolerance,
                    "cell_size": self.cell_size,
                    "grid_size": self.grid_size,
                    "M_s": self.M_s,
                    "A_ex": self.A_ex,
                    "D": self.D,
                    "Ku1": self.Ku1,
                    "alpha": self.alpha,
                    "j_scale": self.j_scale,
                    "step_time": self.step_time,
                    "universe_side": self.universe_side,
                },
                save_code=True,
            )

    def _create_mumax_script(self, step: int = 0) -> str:
        """Create mumax3 simulation script."""
        if step == 0:
            # Initial setup script based on the provided example
            x, y = self.starting_position
            offset_x = self.universe_side / 2
            offset_y = self.universe_side / 2
            mumax_x, mumax_y = x - offset_x, y - offset_y
            script = f"""
{self.grid_params.strip()}

{self.material_params.strip()}

// Initialize with Neel skyrmion at initial position
skyrmion_x := {mumax_x}
skyrmion_y := {mumax_y}
m = neelskyrmion(-1, 1).transl(skyrmion_x,skyrmion_y,0)

// Minimize initial configuration
minimize()

// Save minimized state
SaveAs(m, "m_initial.ovf")
"""
        else:
            # Simulation step script with current application
            # assume current direction is along the axis that's largest in magnitude
            if self.current_action[0] > 0:
                p_x = 1
                p_y = 0
            else:
                p_x = 0
                p_y = 1

            j_magnitude = self.current_action[1] * self.j_scale
            # print(f"{j_magnitude/1e11=}, {p_x=}, {p_y=}, {self.current_action=}")
            script = f"""
{self.grid_params.strip()}

// Material parameters (must match minimization)
{self.material_params.strip()}

// Load previous state
m.LoadFile("skyrmion_minimize.out/{self.current_state_file}")

// Define SOT constants for dynamics
SOTxi := -2.0
alphaH := 0.15
Pol = alphaH
Lambda = 1
Epsilonprime = alphaH/2 * SOTxi
FixedLayer = vector({p_x}, {p_y}, 0)
J = vector(0, 0, {j_magnitude})

// Set up time evolution and output

// Run dynamics simulation
run({self.step_time})
SaveAs(m, "m_step.ovf")
"""
        # for i, line in enumerate(script.split('\n'), 1):
        #    print(f"{i:3d}: {line}")
        return script

    def _preserve_state_file(self, step: int):
        """Move the output state file to preserve it for next step."""
        if step == 0:
            # Initial step, file is already in the right place
            return

        # Move m_step.ovf from skyrmion_steps.out to skyrmion_minimize.out
        source_file = "skyrmion_steps.out/m_step.ovf"
        target_file = f"skyrmion_minimize.out/m_step_{step}.ovf"

        if os.path.exists(source_file):
            # Ensure the target directory exists
            os.makedirs("skyrmion_minimize.out", exist_ok=True)
            shutil.copy2(source_file, target_file)

            # Update current state file for next iteration
            self.current_state_file = f"m_step_{step}.ovf"

    def _run_mumax_simulation(self, step: int = 0) -> bool:
        """Run mumax3 simulation for one step."""
        try:
            # Create simulation script
            # print(f"Running mumax3 simulation for step {step}")
            start = time.time()
            script = self._create_mumax_script(step)
            if step == 0:
                fields = run_mumax3(script, "skyrmion_minimize")
                if not len(fields):
                    raise RuntimeError("Failed to run mumax3 simulation")
                # For step 0, the file is already in the right place
                return fields

            fields = run_mumax3(script, "skyrmion_steps", verbose=False)
            end = time.time()
            _ = end - start
            # print(f"Simulation time: {end - start} seconds")
            if not len(fields):
                raise RuntimeError("Failed to run mumax3 simulation")

            # Preserve the state file for next iteration
            self._preserve_state_file(step)

            return fields

        except Exception as e:
            print(script)
            print(f"Simulation error: {e}")
            return None

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict]:
        """Reset the environment to initial state."""
        super().reset(seed=seed)

        # Reset state file tracking
        self.current_state_file = "m_initial.ovf"

        # Random initial position (avoiding edges)
        margin = self.target_tolerance
        self.starting_position = np.array(
            [
                self.np_random.uniform(margin, self.universe_side - margin),
                self.np_random.uniform(margin, self.universe_side - margin),
            ]
        )
        self.position = self.starting_position.copy()
        # Random target position
        max_attempts = 100
        attempts = 0
        while attempts < max_attempts:
            self.target_position = np.array(
                [
                    self.np_random.uniform(margin, self.universe_side - margin),
                    self.np_random.uniform(margin, self.universe_side - margin),
                ]
            )

            if (
                np.linalg.norm(self.target_position - self.position)
                >= 2 * self.target_tolerance
            ):
                break
            attempts += 1

        if attempts >= max_attempts:
            # Fallback placement
            self.target_position = np.array(
                [
                    (
                        self.universe_side - margin
                        if self.position[0] < self.universe_side / 2
                        else margin
                    ),
                    (
                        self.universe_side - margin
                        if self.position[1] < self.universe_side / 2
                        else margin
                    ),
                ]
            )

        # Initialize defects (simplified for now)
        self.defect_sites = []
        if self.no_defects > 0:
            # Add defect generation logic similar to original environment
            pass

        # Initialize simulation
        self.current_action = np.zeros(2)
        self.step_count = 0
        self.v_x = 0
        self.v_y = 0
        self.trajectory = []
        self.mz_frames = []
        self.terminal_reason = ""
        self.is_success = False

        # Run initial simulation
        fields = self._run_mumax_simulation(step=0)
        if fields is None:
            raise RuntimeError("Failed to initialize mumax3 simulation")

        # a position is stored in the fields
        self.position = _position_from_fields(fields, self.cell_size)
        # Store initial state
        self.trajectory.append(copy.deepcopy(self.position))

        _, normalised_observation = self._get_observation()
        return normalised_observation

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one time step within the environment."""
        self.step_count += 1

        # Clip and store action
        action = np.clip(action, -1.0, 1.0)
        self.current_action = action.copy()

        # Run mumax3 simulation
        fields = self._run_mumax_simulation(step=self.step_count)
        if fields is None:
            # Simulation failed - terminate episode
            self.terminal_reason = "simulation_failed"
            reward = -100.0
            done, truncated = True, True
            observation = self._get_observation()
            info = self._get_info()
            info.update(
                {
                    "TimeLimit.truncated": truncated,
                    "is_success": False,
                    "steps": self.step_count,
                    "terminal_reason": self.terminal_reason,
                }
            )
            return observation, reward, done, truncated, info

        self.position = _position_from_fields(fields, self.cell_size)
        # shape of fields is (m_components, time, grid_x, grid_y)
        self.mz_frames.append(fields[list(fields.keys())[0]][2, 0, ...])
        # Store trajectory
        self.v_x = self.position[0] - self.trajectory[-1][0]
        self.v_y = self.position[1] - self.trajectory[-1][1]
        self.trajectory.append(copy.deepcopy(self.position))

        # Calculate reward and check termination
        reward = self._calculate_reward()
        done, truncated = self._check_termination()

        if done and truncated:
            reward -= 100.0  # penalty for failure

        _, normalised_observation = self._get_observation()
        info = self._get_info()

        if not self.dry:
            wandb.log(
                {
                    "distance_to_target": info["distance_to_target"],
                    "j_direction": self.current_action[0],
                    "j": self.current_action[1],
                    "j_magnitude": self.current_action[1] * self.j_scale,
                }
            )

        info.update(
            {
                "TimeLimit.truncated": truncated,
                "is_success": done and not truncated,
                "steps": self.step_count,
                "terminal_reason": self.terminal_reason,
            }
        )

        if done:
            info["trajectory"] = np.asarray(self.trajectory)
            info["mz_frames"] = self.mz_frames
            info["defects"] = self.defect_sites
            info["target_position"] = self.target_position
            info["starting_position"] = self.starting_position

        return normalised_observation, reward, done, info

    def _calculate_reward(self) -> float:
        """Calculate reward based on distance to target."""
        distance_to_target = np.linalg.norm(self.position - self.target_position)

        # Success reward
        if distance_to_target <= self.target_tolerance:
            return 100.0

        # Distance-based reward
        max_distance = np.sqrt(self.universe_side**2 + self.universe_side**2)
        distance_reward = -distance_to_target / max_distance

        # Penalty for being near edges
        edge_penalty = 0.0
        margin = self.cell_size * 3
        if (
            self.position[0] < margin
            or self.position[0] > self.universe_side - margin
            or self.position[1] < margin
            or self.position[1] > self.universe_side - margin
        ):
            edge_penalty = -1.0

        # Small penalty for high current
        current_penalty = -0.01 * np.abs(self.current_action[1])

        # Time penalty
        time_penalty = -0.01

        return distance_reward + edge_penalty + current_penalty + time_penalty

    def _check_termination(self) -> tuple[bool, bool]:
        """Check if episode should terminate."""
        done, truncated = False, False
        self.is_success = False

        # Success: reached target
        if (
            np.linalg.norm(self.position - self.target_position)
            <= self.target_tolerance
        ):
            self.is_success = True
            self.terminal_reason = "success"
            done, truncated = True, False

        # Failure: out of bounds
        elif (
            self.position[0] < self.cell_size
            or self.position[0] > (self.universe_side - self.cell_size)
            or self.position[1] < self.cell_size
            or self.position[1] > (self.universe_side - self.cell_size)
        ):
            self.terminal_reason = "out_of_bounds"
            done, truncated = True, True

        # Truncation: max steps exceeded
        elif self.step_count >= self.max_steps:
            self.terminal_reason = "max_steps"
            done, truncated = True, True

        return done, truncated

    def _get_observation(self) -> np.ndarray:
        """Get flattened observation (original behavior)."""
        # Flatten magnetization data
        raw_observation = [
            self.position[0],
            self.position[1],
            self.target_position[0],
            self.target_position[1],
            self.current_action[0],
            self.current_action[1],
            self.v_x,
            self.v_y,
        ]
        normalised_observation = []
        for i, k in enumerate(self.observation_bounds.keys()):
            normalised_observation.append(
                normalise_observation_unit(
                    raw_observation[i], k, self.observation_bounds
                )
            )

        return np.asarray(raw_observation), np.asarray(normalised_observation)

    def _get_info(self) -> dict[str, Any]:
        """Get additional information."""
        return {
            "distance_to_target": np.linalg.norm(self.position - self.target_position),
            "target_position": self.target_position.copy(),
            "target_tolerance": self.target_tolerance,
            "universe_side": self.universe_side,
            "step_count": self.step_count,
            "success": np.linalg.norm(self.position - self.target_position)
            <= self.target_tolerance,
            "position": self.position.copy(),
            "cell_size": self.cell_size,
            "grid_size": self.grid_size,
            "M_s": self.M_s,
            "A_ex": self.A_ex,
            "D": self.D,
            "Ku1": self.Ku1,
            "alpha": self.alpha,
        }

    def render(self, mode="rgb_array"):
        """Render the environment."""
        if len(self.trajectory) < 2:
            return

        uuid_ = uuid.uuid4()
        path = f"skyrmion_mumax_plot_{uuid_}.gif"
        r = self.create_animation(path, trace=True)
        if r is not None and not self.dry:
            wandb.log({"skyrmion_mumax_plot": wandb.Video(path)})
            if os.path.exists(path):
                os.remove(path)

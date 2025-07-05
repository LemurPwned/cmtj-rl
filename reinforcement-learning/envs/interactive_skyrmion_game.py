import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from env_utils import unnormalise_observation
from matplotlib.widgets import Button, Slider
from skyrmion_box_env import SkyrmionBoxEnv


class InteractiveSkyrmionGame:
    """
    Interactive game interface for the SkyrmionBoxEnv where users can manually
    control the current at each step and watch the skyrmion move.
    """

    def __init__(self, env_kwargs=None):
        """Initialize the interactive game."""
        if env_kwargs is None:
            env_kwargs = {
                "box_width": 5.0,
                "box_height": 5.0,
                "max_steps": 500,
                "gilbert_damping": 0.1,
                "spin_hall_angle": 0.15,
                "no_defects": 3,  # Add some defects for visualization
                "dry": True,
            }

        # Create environment
        self.env = SkyrmionBoxEnv(**env_kwargs)

        # Game state
        self.current_obs = None
        self.current_obs_denorm = None  # Store denormalized observations
        self.game_active = False
        self.step_count = 0

        # User input values
        self.j_x = 0.0
        self.j_y = 0.0

        # Defect visualization elements
        self.defect_circles = []

        # Setup the interactive plot
        self.setup_plot()

    def setup_plot(self):
        """Setup the interactive matplotlib plot."""
        self.fig, (self.ax_main, self.ax_controls) = plt.subplots(1, 2, figsize=(15, 8))

        # Main plot setup
        self.ax_main.set_xlim(-0.5, self.env.box_width + 0.5)
        self.ax_main.set_ylim(-0.5, self.env.box_height + 0.5)
        self.ax_main.set_aspect("equal")
        self.ax_main.set_xlabel("X (μm)")
        self.ax_main.set_ylabel("Y (μm)")
        self.ax_main.set_title("Interactive Skyrmion Control Game - Actual Scale (μm)")

        # Draw box
        box = patches.Rectangle(
            (0, 0),
            self.env.box_width,
            self.env.box_height,
            linewidth=2,
            edgecolor="black",
            facecolor="none",
        )
        self.ax_main.add_patch(box)

        # Initialize skyrmion with realistic size (typical skyrmion ~100-200 nm diameter)
        self.skyrmion_circle = patches.Circle(
            (0, 0),
            0.1,
            linewidth=2,
            edgecolor="red",
            facecolor="red",  # 0.1 μm radius = 200 nm diameter
        )
        self.ax_main.add_patch(self.skyrmion_circle)

        self.target_circle = patches.Circle(
            (0, 0),
            0.1,
            linewidth=2,
            edgecolor="green",
            facecolor="lightgreen",
            alpha=0.5,
        )
        self.ax_main.add_patch(self.target_circle)

        # Initialize defect circles (will be updated in reset)
        self.defect_circles = []

        # Trajectory line
        (self.trajectory_line,) = self.ax_main.plot(
            [], [], "lightgray", linewidth=1, alpha=0.7
        )

        # Velocity arrow
        self.velocity_arrow = self.ax_main.annotate(
            "",
            xy=(0, 0),
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="blue", lw=2),
        )

        # Setup control panel
        self.setup_controls()

        # Status text
        self.status_text = self.fig.text(
            0.02, 0.95, "", fontsize=10, verticalalignment="top"
        )

    def setup_controls(self):
        """Setup the control panel with buttons and sliders."""
        self.ax_controls.set_xlim(0, 1)
        self.ax_controls.set_ylim(0, 1)
        self.ax_controls.axis("off")
        self.ax_controls.set_title("Controls")

        # Current input fields
        self.ax_controls.text(
            0.05, 0.9, "Current Controls:", fontsize=12, weight="bold"
        )
        self.ax_controls.text(0.05, 0.82, "J_x (normalized):", fontsize=10)
        self.ax_controls.text(0.05, 0.67, "J_y (normalized):", fontsize=10)

        # Horizontal sliders for current input - positioned within the control panel
        ax_jx = plt.axes([0.55, 0.82, 0.35, 0.03])  # [left, bottom, width, height]
        ax_jy = plt.axes([0.55, 0.67, 0.35, 0.03])

        self.slider_jx = Slider(
            ax_jx, "", -1.0, 1.0, valinit=0.0, valfmt="%.2f", orientation="horizontal"
        )
        self.slider_jy = Slider(
            ax_jy, "", -1.0, 1.0, valinit=0.0, valfmt="%.2f", orientation="horizontal"
        )

        self.slider_jx.on_changed(self.update_jx)
        self.slider_jy.on_changed(self.update_jy)

        # Control buttons
        ax_start = plt.axes([0.55, 0.45, 0.15, 0.06])
        ax_step = plt.axes([0.55, 0.35, 0.15, 0.06])
        ax_reset = plt.axes([0.55, 0.25, 0.15, 0.06])

        self.btn_start = Button(ax_start, "Start Game")
        self.btn_step = Button(ax_step, "Take Step")
        self.btn_reset = Button(ax_reset, "Reset")

        self.btn_start.on_clicked(self.start_game)
        self.btn_step.on_clicked(self.take_step)
        self.btn_reset.on_clicked(self.reset_game)

        # Info display
        self.ax_controls.text(0.05, 0.15, "Game Info:", fontsize=12, weight="bold")
        self.info_text = self.ax_controls.text(
            0.05, 0.05, "", fontsize=9, verticalalignment="top"
        )

    def update_jx(self, val):
        """Update J_x value from slider."""
        self.j_x = val

    def update_jy(self, val):
        """Update J_y value from slider."""
        self.j_y = val

    def start_game(self, event):
        """Start a new game."""
        self.reset_game(event)
        self.game_active = True
        self.update_status(
            "Game started! Use the current sliders and click 'Take Step'"
        )

    def reset_game(self, event):
        """Reset the game to initial state."""
        self.current_obs = self.env.reset()
        # Denormalize the observation for display
        self.current_obs_denorm = unnormalise_observation(
            self.current_obs, self.env.observation_bounds
        )
        self.step_count = 0
        self.game_active = True

        # Reset input values
        self.j_x = 0.0
        self.j_y = 0.0
        self.slider_jx.reset()
        self.slider_jy.reset()

        # Update defect visualization
        self.update_defects()

        # Update display
        self.update_display()
        self.update_status("Game reset! Click 'Start Game' to begin")

    def update_defects(self):
        """Update defect visualization based on current environment state."""
        # Remove existing defect circles
        for circle in self.defect_circles:
            circle.remove()
        self.defect_circles = []

        # Add new defect circles at actual scale
        if hasattr(self.env, "defect_sites") and self.env.defect_sites:
            for defect in self.env.defect_sites:
                magnitude, x, y, radius = defect
                print(f"Defect: {magnitude=:.2f}, {x=:.2f}, {y=:.2f}, {radius=:.2f}")

                # Keep actual scale in micrometers - no artificial scaling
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
                self.ax_main.add_patch(defect_circle)
                self.defect_circles.append(defect_circle)

    def take_step(self, event):
        """Take one step in the environment with current user input."""
        print(f"Taking step with current: {self.j_x}, {self.j_y}")
        if not self.game_active:
            print("Game not active")
            self.update_status("Please start the game first!")
            return

        # Create action from user input
        action = np.array([self.j_x, self.j_y], dtype=np.float32)

        # Take step in environment
        print(f"Action: {action}")
        obs, _, done, info = self.env.step(action)

        self.current_obs = obs
        # Denormalize the observation for display
        self.current_obs_denorm = unnormalise_observation(
            obs, self.env.observation_bounds
        )
        self.step_count += 1

        # Update display
        self.update_display()

        # Check game status
        if done:
            print("Game over due to done. Reason: ", info)
            if info.get("is_success", False):
                self.update_status(
                    f"🎉 SUCCESS! Reached target in {self.step_count} steps!"
                )
            elif info.get("TimeLimit.truncated", False):
                self.update_status(f"⏰ Time limit reached! ({self.step_count} steps)")
            else:
                self.update_status("💥 Game over! Skyrmion went out of bounds")
            self.game_active = False
        else:
            distance = info["distance_to_target"]
            self.update_status(
                f"Step {self.step_count}: Distance to target = {distance:.3f} μm"
            )

    def update_display(self):
        """Update the visual display with current state."""
        if self.current_obs_denorm is None:
            return

        # Extract position and target from denormalized observation
        # Order: [x, y, target_x, target_y, box_width, box_height, v_x, v_y, j_x, j_y]
        pos_x, pos_y = self.current_obs_denorm[0], self.current_obs_denorm[1]
        target_x, target_y = self.current_obs_denorm[2], self.current_obs_denorm[3]
        vel_x, vel_y = self.current_obs_denorm[6], self.current_obs_denorm[7]

        # Update skyrmion position
        self.skyrmion_circle.center = (pos_x, pos_y)

        # Update target position and size (actual scale)
        self.target_circle.center = (target_x, target_y)
        self.target_circle.set_radius(self.env.target_tolerance)

        # Update trajectory
        if len(self.env.trajectory) > 1:
            traj = np.array(self.env.trajectory)
            self.trajectory_line.set_data(traj[:, 0], traj[:, 1])

        # Update velocity arrow with proper scaling
        if np.linalg.norm([vel_x, vel_y]) > 1e-6:
            # Scale velocity for visualization - velocity is in μm/s
            # Use adaptive scaling to keep arrows visible but proportional
            velocity_magnitude = np.linalg.norm([vel_x, vel_y])

            # Base scale factor
            scale = 1e-6

            # Adaptive scaling based on velocity magnitude
            if velocity_magnitude > 1e6:  # Very high velocity
                scale = 1e-7
            elif velocity_magnitude > 1e5:  # High velocity
                scale = 1e-6
            elif velocity_magnitude > 1e4:  # Medium velocity
                scale = 1e-5
            else:  # Low velocity
                scale = 1e-4

            # Ensure arrow doesn't exceed reasonable size
            arrow_length = velocity_magnitude * scale
            max_arrow_length = min(self.env.box_width, self.env.box_height) * 0.2
            if arrow_length > max_arrow_length:
                scale = max_arrow_length / velocity_magnitude

            self.velocity_arrow.set_position((pos_x, pos_y))
            self.velocity_arrow.xy = (pos_x + vel_x * scale, pos_y + vel_y * scale)
        else:
            self.velocity_arrow.set_position((pos_x, pos_y))
            self.velocity_arrow.xy = (pos_x, pos_y)

        # Update info panel with defect information
        defect_info = ""
        if hasattr(self.env, "defect_sites") and self.env.defect_sites:
            defect_info = (
                f"\nDefects: {len(self.env.defect_sites)} "
                f"(radii: {[f'{d[3]:.1f}' for d in self.env.defect_sites]} μm)"
            )

        info_text = f"""Position: ({pos_x:.2f}, {pos_y:.2f}) μm
Target: ({target_x:.2f}, {target_y:.2f}) μm
Velocity: ({vel_x:.1e}, {vel_y:.1e}) μm/s
Current: ({self.j_x:.2f}, {self.j_y:.2f})
Steps: {self.step_count}/{self.env.max_steps}{defect_info}"""

        self.info_text.set_text(info_text)

        # Refresh display
        self.fig.canvas.draw()

    def update_status(self, message):
        """Update the status message."""
        self.status_text.set_text(f"Status: {message}")
        self.fig.canvas.draw()

    def run(self):
        """Run the interactive game."""
        self.update_status(
            "Welcome! Click 'Reset' to initialize, then 'Start Game' to begin"
        )
        plt.show()


def main():
    """Main function to run the interactive game."""
    print("Starting Interactive Skyrmion Game...")
    print("\nInstructions:")
    print("1. Click 'Reset' to initialize the game")
    print("2. Click 'Start Game' to begin")
    print(
        "3. Use the sliders to set current values J_x and J_y (normalized between -1 and 1)"
    )
    print("4. Click 'Take Step' to apply the current and move the skyrmion")
    print("5. Goal: Navigate the red skyrmion to the green target area")
    print("\nPhysics (All dimensions in micrometers):")
    print("- The skyrmion follows Thiele's equation of motion")
    print("- Current creates forces that move the skyrmion")
    print("- Gyrovector causes the skyrmion to move perpendicular to applied force")
    print("- Red circle: skyrmion (~200 nm diameter)")
    print("- Green circle: target area")
    print("- Orange circles: repulsive defects, Blue circles: attractive defects")
    print("- All dimensions are shown at actual scale in micrometers")
    print("- Try different current combinations to understand the physics!")

    # Environment parameters - realistic scales in micrometers
    env_config = {
        "box_width": 5.0,  # 5 μm
        "box_height": 5.0,  # 5 μm
        "max_steps": 500,
        "target_tolerance": 0.3,  # 300 nm
        "gilbert_damping": 0.1,
        "spin_hall_angle": 0.15,
        "no_defects": 1,  # Add defects to make the game more interesting
        "dt": 1e-5,
        "dry": True,  # Don't log to wandb for interactive game
    }

    # Create and run the game
    game = InteractiveSkyrmionGame(env_config)
    game.run()


if __name__ == "__main__":
    main()

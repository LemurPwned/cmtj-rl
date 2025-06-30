import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from env_utils import unnormalise_observation
from matplotlib.widgets import Button, TextBox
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
        self.ax_main.set_title("Interactive Skyrmion Control Game")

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

        # Initialize skyrmion and target (will be updated in reset)
        self.skyrmion_circle = patches.Circle(
            (0, 0), 0.2, linewidth=2, edgecolor="red", facecolor="red"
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
        """Setup the control panel with buttons and input fields."""
        self.ax_controls.set_xlim(0, 1)
        self.ax_controls.set_ylim(0, 1)
        self.ax_controls.axis("off")
        self.ax_controls.set_title("Controls")

        # Current input fields
        self.ax_controls.text(0.1, 0.9, "Current Controls:", fontsize=12, weight="bold")
        self.ax_controls.text(0.1, 0.8, "J_x (normalized [-1,1]):", fontsize=10)
        self.ax_controls.text(0.1, 0.65, "J_y (normalized [-1,1]):", fontsize=10)

        # Text boxes for current input
        ax_jx = plt.axes([0.65, 0.78, 0.15, 0.05])
        ax_jy = plt.axes([0.65, 0.63, 0.15, 0.05])

        self.textbox_jx = TextBox(ax_jx, "", initial="0.0")
        self.textbox_jy = TextBox(ax_jy, "", initial="0.0")

        self.textbox_jx.on_submit(self.update_jx)
        self.textbox_jy.on_submit(self.update_jy)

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
        self.ax_controls.text(0.1, 0.15, "Game Info:", fontsize=12, weight="bold")
        self.info_text = self.ax_controls.text(
            0.1, 0.05, "", fontsize=9, verticalalignment="top"
        )

    def update_jx(self, text):
        """Update J_x value from text input."""
        try:
            self.j_x = float(text)
            self.j_x = np.clip(self.j_x, -1.0, 1.0)
        except ValueError:
            self.j_x = 0.0
        self.textbox_jx.set_val(f"{self.j_x:.2f}")

    def update_jy(self, text):
        """Update J_y value from text input."""
        try:
            self.j_y = float(text)
            self.j_y = np.clip(self.j_y, -1.0, 1.0)
        except ValueError:
            self.j_y = 0.0
        self.textbox_jy.set_val(f"{self.j_y:.2f}")

    def start_game(self, event):
        """Start a new game."""
        self.reset_game(event)
        self.game_active = True
        self.update_status(
            "Game started! Use the current controls and click 'Take Step'"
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
        self.textbox_jx.set_val("0.0")
        self.textbox_jy.set_val("0.0")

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

        # Add new defect circles
        if hasattr(self.env, "defect_sites") and self.env.defect_sites:
            for defect in self.env.defect_sites:
                magnitude, x, y, radius = defect

                # Scale the visual radius for better visibility
                visual_radius = (
                    abs(radius) * 1e10
                )  # Convert from very small to visible scale
                visual_radius = max(
                    0.1, min(0.3, visual_radius)
                )  # Clamp between 0.1 and 0.3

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
        if not self.game_active:
            self.update_status("Please start the game first!")
            return

        # Create action from user input
        action = np.array([self.j_x, self.j_y], dtype=np.float32)

        # Take step in environment
        obs, reward, terminated, info = self.env.step(action)
        self.current_obs = obs
        # Denormalize the observation for display
        self.current_obs_denorm = unnormalise_observation(
            obs, self.env.observation_bounds
        )
        self.step_count += 1

        # Update display
        self.update_display()

        # Check game status
        if terminated:
            if info.get("is_success", False):
                self.update_status(
                    f"🎉 SUCCESS! Reached target in {self.step_count} steps!"
                )
            elif info.get("TimeLimit.truncated", False):
                self.update_status(f"⏰ Time limit reached! ({self.step_count} steps)")
            else:
                self.update_status(f"💥 Game over! Skyrmion went out of bounds")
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

        # Update target position and size
        self.target_circle.center = (target_x, target_y)
        self.target_circle.set_radius(self.env.target_tolerance)

        # Update trajectory
        if len(self.env.trajectory) > 1:
            traj = np.array(self.env.trajectory)
            self.trajectory_line.set_data(traj[:, 0], traj[:, 1])

        # Update velocity arrow
        if np.linalg.norm([vel_x, vel_y]) > 1e-6:
            # Scale velocity for visualization (velocity is in μm/s, scale it down)
            scale = 1e-5  # Adjust this scale factor as needed for visibility
            self.velocity_arrow.set_position((pos_x, pos_y))
            self.velocity_arrow.xy = (pos_x + vel_x * scale, pos_y + vel_y * scale)
        else:
            self.velocity_arrow.set_position((pos_x, pos_y))
            self.velocity_arrow.xy = (pos_x, pos_y)

        # Update info panel with defect information
        defect_info = ""
        if hasattr(self.env, "defect_sites") and self.env.defect_sites:
            defect_info = f"\nDefects: {len(self.env.defect_sites)}"

        info_text = f"""Position: ({pos_x:.2f}, {pos_y:.2f}) μm
Target: ({target_x:.2f}, {target_y:.2f}) μm
Velocity: ({vel_x:.1f}, {vel_y:.1f}) μm/s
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
    print("3. Enter current values J_x and J_y (normalized between -1 and 1)")
    print("4. Click 'Take Step' to apply the current and move the skyrmion")
    print("5. Goal: Navigate the red skyrmion to the green target area")
    print("\nPhysics:")
    print("- The skyrmion follows Thiele's equation of motion")
    print("- Current creates forces that move the skyrmion")
    print("- Gyrovector causes the skyrmion to move perpendicular to applied force")
    print("- Orange circles: repulsive defects, Blue circles: attractive defects")
    print("- Try different current combinations to understand the physics!")

    # Environment parameters - you can modify these
    env_config = {
        "box_width": 5.0,
        "box_height": 5.0,
        "max_steps": 500,
        "target_tolerance": 0.3,
        "gilbert_damping": 0.1,
        "spin_hall_angle": 0.15,
        "no_defects": 3,  # Add defects to make the game more interesting
        "dt": 1e-5,
        "dry": True,  # Don't log to wandb for interactive game
    }

    # Create and run the game
    game = InteractiveSkyrmionGame(env_config)
    game.run()


if __name__ == "__main__":
    main()

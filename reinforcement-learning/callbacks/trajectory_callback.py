import matplotlib.pyplot as plt
from envs.perp_switching_SOT import collect_n_successful_trajectories, plot_trajectories
from stable_baselines3.common.callbacks import BaseCallback

import wandb


class SwitchingTrajectoryCollectionCallback(BaseCallback):
    def __init__(
        self,
        run_id,
        collect_freq=10000,  # Collect every N steps
        n_trajectories=100,  # Number of trajectories to collect
        max_attempts=150,  # Max attempts to get successful trajectories
        verbose=0,
    ):
        super().__init__(verbose)
        # Those variables will be accessible in the callback
        # (they are defined in the base class)
        # The RL model
        # self.model = None  # type: BaseAlgorithm
        # An alias for self.model.get_env(), the environment used for training
        # self.training_env # type: VecEnv
        # Number of time the callback was called
        # self.n_calls = 0  # type: int
        # num_timesteps = n_envs * n times env.step() was called
        # self.num_timesteps = 0  # type: int
        # local and global variables
        # self.locals = {}  # type: Dict[str, Any]
        # self.globals = {}  # type: Dict[str, Any]
        # The logger object, used to report things in the terminal
        # self.logger # type: stable_baselines3.common.logger.Logger
        # Sometimes, for event callback, it is useful
        # to have access to the parent object
        # self.parent = None  # type: Optional[BaseCallback]

        self.run_id = run_id
        self.collect_freq = collect_freq
        self.n_trajectories = n_trajectories
        self.max_attempts = max_attempts

    def _on_step(self) -> bool:
        # Check if we should collect trajectories at this step
        if self.num_timesteps % self.collect_freq == 0:
            # Only collect for sot_switching environments
            print(f"\n--- Collecting trajectories at step {self.num_timesteps} ---")
            try:
                # Collect trajectories
                trajectories = collect_n_successful_trajectories(
                    self.model,
                    self.training_env,
                    n_trajectories=self.n_trajectories,
                    max_attempts=self.max_attempts,
                )

                if trajectories:
                    # Plot trajectories
                    fig = plot_trajectories(trajectories, alpha=0.1)

                    # Save the figure
                    trajectory_path = f"./logs/{self.run_id}/trajectories_step_{self.num_timesteps}.png"
                    fig.savefig(trajectory_path, dpi=150, bbox_inches="tight")

                    # Log to wandb
                    wandb.log(
                        {
                            "trajectories_step": wandb.Image(trajectory_path),
                            "trajectory_collection_step": self.num_timesteps,
                            "num_collected_trajectories": len(trajectories),
                        },
                        step=self.num_timesteps,
                    )

                    print(
                        f"Collected {len(trajectories)} trajectories and uploaded to wandb"
                    )

                    # Close the figure to free memory

                    plt.close(fig)

                else:
                    print("No successful trajectories collected")

            except Exception as e:
                print(f"Error collecting trajectories: {e}")

        return True

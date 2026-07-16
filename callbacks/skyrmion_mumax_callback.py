import os
import traceback
import uuid

from envs.skyrmion_box_env_mumax import from_fields_and_trajectory
from stable_baselines3.common.callbacks import BaseCallback

import wandb


class SkyrmionMumaxTrajectoryCollectionCallback(BaseCallback):
    def __init__(
        self,
        run_id,
        collect_freq=10000,  # Collect every N steps
        n_trajectories=3,  # Number of trajectories to collect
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

    def _on_step(self) -> bool:
        # Check if we should collect trajectories at this step
        if self.num_timesteps % self.collect_freq == 0:
            # Only collect for sot_switching environments
            print(
                f"\n--- Collecting skyrmion trajectories at step {self.num_timesteps} ---"
            )
            try:
                # generate sample 2D skyrmion trajectories
                for _ in range(self.n_trajectories):
                    observation = self.training_env.reset()
                    done = False
                    state = None
                    c = 0
                    print("\tStarting trajectory")
                    while not done:
                        c += 1
                        action, state = self.model.predict(observation, state=state)
                        observation, _, done, info = self.training_env.step(action)
                        if done:
                            # self.training_env.render()
                            trajectory = info[0]["trajectory"]
                            mz_frames = info[0]["mz_frames"]
                            target_position = info[0]["target_position"]
                            cell_size = info[0]["cell_size"]
                            uuid_ = uuid.uuid4()
                            reason = info[0]["terminal_reason"]
                            start_pos = info[0]["starting_position"]
                            path = f"skyrmion_box_plot_{uuid_}.gif"
                            r = from_fields_and_trajectory(
                                mz_frames=mz_frames,
                                trajectory=trajectory,
                                save_path=path,
                                target_position=target_position,
                                cell_size=cell_size,
                                reason=reason,
                            )
                            if r:
                                wandb.log(
                                    {
                                        "skyrmion_box_plot": wandb.Video(
                                            path,
                                            caption=f"Reason: {reason}. Staring pos: {start_pos}",
                                        )
                                    }
                                )
                                os.remove(path)
                                print(f"Done: after {c} steps")
                            break
            except Exception as e:
                print(f"Error collecting trajectories: {e}")
                print(traceback.format_exc())
            print(f"--- Collected {self.n_trajectories} trajectories ---")
        return True

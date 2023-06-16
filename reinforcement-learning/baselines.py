from stable_baselines3 import PPO
from stable_baselines3 import DQN, HER, SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.callbacks import EvalCallback

simple_env = False
MAX_STEPS = 150
LOG_INTERVAL = 500
net_config = {
    "gamma": 0.99,
    # "exploration_fraction": 0.2,
    # "exploration_final_eps": 0.07,
    # "target_update_interval": 600,
    # "learning_starts": 1000,
    # "buffer_size": 10000,
    # "batch_size": 256,
    # "learning_rate": 1e-4,
    # "policy_kwargs": dict(net_arch=[256, 256]),
    "seed": 2,
}
config = {"max_steps": MAX_STEPS, **net_config, "eval_episodes": 50}

if simple_env:
    from simple_env import SynchronisationEnvironment
    proj = 'RL-cmtj'
    env = SynchronisationEnvironment(5, size=500, obs_noise_std=0.08)
    num_episodes = 6000
else:
    from osc_env import OscillatorEnv
    proj = "Coupling-RL"
    env = OscillatorEnv(int_time=1e-12,
                        sim_time=10e-9,
                        encode=False,
                        continuous_action=True,
                        max_steps=MAX_STEPS)
    num_episodes = int(1.2e6)

model = SAC(
    "MlpPolicy",
    env,
    verbose=1,
    # train_freq=16,
    # gradient_steps=8,
    **net_config,
)
print("STARTING TRAINING")
mean_reward, std_reward = evaluate_policy(
    model,
    model.get_env(),
    deterministic=True,
    n_eval_episodes=config["eval_episodes"],
)
print("Before Training")
print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
# model.learn(total_timesteps=10_000, log_interval=1)

eval_callback = EvalCallback(model.get_env(),
                             best_model_save_path="./logs/",
                             log_path="./logs/",
                             n_eval_episodes=config["eval_episodes"],
                            #  eval_freq=LOG_INTERVAL*2,
                             deterministic=True,
                             render=False)
model.learn(num_episodes, callback=eval_callback, log_interval=LOG_INTERVAL)
# vec_env = model.get_env()
# obs = vec_env.reset()
# for i in range(num_episodes):
#     action, _states = model.predict(obs, deterministic=True)
#     obs, reward, done, info = vec_env.step(action)
#     # vec_env.render()
#     # VecEnv resets automatically
#     # if done:
#     #   obs = env.reset()
#     if i % LOG_INTERVAL == 0:
#         mean_reward, std_reward = evaluate_policy(
#             model,
#             model.get_env(),
#             deterministic=True,
#             n_eval_episodes=config["eval_episodes"])
#         print(f"[{i}] mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")
# # env.close()
print("DONE TRAINING")
mean_reward, std_reward = evaluate_policy(
    model,
    model.get_env(),
    deterministic=True,
    n_eval_episodes=config["eval_episodes"])

print(f"mean_reward:{mean_reward:.2f} +/- {std_reward:.2f}")

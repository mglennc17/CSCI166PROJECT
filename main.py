import gymnasium as gym
import ale_py
import matplotlib.pyplot as plt
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_atari_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecVideoRecorder
import time

gym.register_envs(ale_py)

# learning rate decay
def learning_rate_schedule(progress_remaining):
  initial_learning_rate = 0.0001
  final_learning_rate = 0.00001
  return final_learning_rate + (initial_learning_rate - final_learning_rate) * progress_remaining


# render intial state of environment
def init_rend(env,selected_env,obs):
  frame = env.render()
  plt.figure(figsize=(5, 7))
  plt.imshow(frame)
  plt.axis("off")
  plt.title(selected_env+" -- Initial State")
  plt.show()

  print("Observation shape:", obs.shape)
  print("Rendered frame shape:", frame.shape)
  env.close()


def track_training_loss(model):
  loss_history = []
  original_train = model.train

  def train_with_loss_tracking(gradient_steps, batch_size=100):
    original_train(gradient_steps, batch_size)
    loss_history.append(
        (model.num_timesteps, model.logger.name_to_value["train/loss"])
    )

  model.train = train_with_loss_tracking
  return loss_history


def stop_tracking_training_loss(model):
  del model.train


def track_training_rewards():
  reward_history = []

  def record_episode_rewards(locals_, globals_):
    timesteps = locals_["self"].num_timesteps
    for done, info in zip(locals_["dones"], locals_["infos"]):
      if done and "episode" in info:
        reward_history.append((timesteps, info["episode"]["r"]))
    return True

  return reward_history, record_episode_rewards


def plot_training_loss(loss_history, selected_env, chart_path):
  if not loss_history:
    print("No training loss values were recorded; no loss chart was generated.")
    return

  timesteps, losses = zip(*loss_history)
  fig, ax = plt.subplots(figsize=(10, 5))
  ax.plot(timesteps, losses)
  ax.set_title(f"{selected_env} -- DQN Training Loss")
  ax.set_xlabel("Environment Timesteps")
  ax.set_ylabel("Mean Huber Loss")
  ax.grid(True)
  fig.tight_layout()
  fig.savefig(chart_path)
  print(f"Training loss chart saved as: {chart_path}")
  plt.show()
  plt.close(fig)


def plot_training_rewards(reward_history, selected_env, chart_path):
  if not reward_history:
    print("No completed episodes were recorded; no reward chart was generated.")
    return

  timesteps, rewards = zip(*reward_history)
  fig, ax = plt.subplots(figsize=(10, 5))
  ax.plot(timesteps, rewards)
  ax.set_title(f"{selected_env} -- DQN Episode Rewards")
  ax.set_xlabel("Environment Timesteps")
  ax.set_ylabel("Episode Reward")
  ax.grid(True)
  fig.tight_layout()
  fig.savefig(chart_path)
  print(f"Training reward chart saved as: {chart_path}")
  plt.show()
  plt.close(fig)


def train(selected_env,selected_policy,selected_timesteps):
  n_envs = 4
  safe_env_name = selected_env.replace("/", "_")
  model_name = f"{safe_env_name}_DQN"

  def make_env():
    gym.register_envs(ale_py)
    return gym.make(selected_env, render_mode="rgb_array", frameskip=1)

  vec_env = make_atari_env(
    make_env,
    n_envs=n_envs,
    seed=0,
    wrapper_kwargs={
        "terminal_on_life_loss": False,
        "frame_skip": 4
    },
    vec_env_cls=SubprocVecEnv,
    vec_env_kwargs={"start_method": "spawn"},
  )
  vec_env = VecFrameStack(
    vec_env,
    n_stack=4,
  )
  model = DQN(
    device="cuda",
    policy=selected_policy,
    env=vec_env,
    verbose=1,
    buffer_size=500_000,
    learning_starts=min(80_000, selected_timesteps // 10),
    learning_rate=learning_rate_schedule,
    batch_size=32,
    train_freq=4,
    gradient_steps=n_envs,
    target_update_interval=10_000,
    exploration_fraction=0.5,
    exploration_initial_eps=1.0,
    exploration_final_eps=0.1,
  )
  loss_history = track_training_loss(model)
  reward_history, reward_callback = track_training_rewards()

  def training_callback(locals_, globals_):
    reward_callback(locals_, globals_)
    timesteps = locals_["self"].num_timesteps
    for percentage in (25, 50, 75, 100):
      target_timesteps = (selected_timesteps * percentage + 99) // 100
      if timesteps >= target_timesteps and percentage not in recorded_intervals:
        record_gameplay(
            locals_["self"],
            selected_env,
            model_name,
            percentage,
        )
        recorded_intervals.add(percentage)
    return True

  recorded_intervals = set()
  model.learn(
    total_timesteps=selected_timesteps,
    callback=training_callback,
    log_interval=10,
    progress_bar=True,
  )
  stop_tracking_training_loss(model)

  model.save(model_name)
  loss_chart_name = f"{model_name}_loss.png"
  plot_training_loss(loss_history, selected_env, loss_chart_name)
  reward_chart_name = f"{model_name}_reward.png"
  plot_training_rewards(reward_history, selected_env, reward_chart_name)

  print(f"Model saved as: {model_name}.zip")

def record_gameplay(video_model, selected_env, model_name, percentage):
  vec_env = make_atari_env(
    selected_env,
    n_envs=1,
    seed=0,
    env_kwargs={"frameskip": 1},
    wrapper_kwargs={
        "terminal_on_life_loss": False,
        "frame_skip": 4,
    },
  )

  # Stack four frames from the single environment
  vec_env = VecFrameStack(vec_env, n_stack=4)

  # Record up to 1,000 environment steps
  video_length = 10_000
  video_folder = "atari_videos"
  interval_name = f"{model_name}-training-{percentage}pct"

  eval_env = VecVideoRecorder(
    vec_env,
    video_folder=video_folder,
    record_video_trigger=lambda step: step == 0,
    video_length=video_length,
    name_prefix=interval_name,
  )

  obs = eval_env.reset()

  # Additional wall-clock safety limit
  max_seconds = 300
  start_time = time.time()
  step_count = 0

  while (
    step_count < video_length
    and time.time() - start_time < max_seconds
  ):
    action, _states = video_model.predict(
        obs,
        deterministic=True,
    )

    obs, rewards, dones, infos = eval_env.step(action)
    step_count += 1

  eval_env.close()

  elapsed = time.time() - start_time

  print(
      f"Recorded {step_count} steps at {percentage}% training "
      f"in {elapsed:.1f} seconds."
  )
  print(f"Video saved in: {video_folder}/")

if __name__ == "__main__":
  KingKongID = 53

  atari_envs = [
      env_id for env_id in gym.envs.registry.keys()
      if env_id.startswith("ALE/")
  ]
  for i, env_id in enumerate(atari_envs):
      print(i, env_id)

  selected_env = atari_envs[KingKongID]
  KingKongEnv = gym.make(selected_env, render_mode="rgb_array")
  obs, info = KingKongEnv.reset()

  # init_rend(KingKongEnv,selected_env,obs)

  KingKongTimesteps = 10_000_000
  KingKongPolicy = "CnnPolicy"
  train(selected_env,KingKongPolicy,KingKongTimesteps)
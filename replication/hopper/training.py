# Training settings and run records, adapted from Lab 8.
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import gymnasium as gym


FULL = 300000                            # training steps per policy
HOPPER = "Hopper-v5"
SEEDS = range(5)


def make_agent(method, seed, env_id):
    """An agent with the training settings for this task."""
    from stable_baselines3 import DDPG, TD3
    from stable_baselines3.common.noise import NormalActionNoise
    env = gym.make(env_id)
    hidden, batch, start, sd = [400, 300], 100, 1000, 0.1
    n = env.action_space.shape[0]
    noise = NormalActionNoise(mean=np.zeros(n), sigma=sd * np.ones(n))
    algo = {"DDPG": DDPG, "TD3": TD3}[method]
    return algo("MlpPolicy", env, seed=seed, action_noise=noise, device="cpu", batch_size=batch,
                learning_starts=start, policy_kwargs={"net_arch": hidden})


def versions():
    """The software and the hardware of this run, as a dictionary, for the configuration files and the README."""
    import gymnasium
    import torch
    out = {"python": platform.python_version(), "torch": torch.__version__, "gymnasium": gymnasium.__version__,
           "numpy": np.__version__, "processor": platform.processor() or platform.machine(), "system": platform.system()}
    try:
        import stable_baselines3
        out["stable_baselines3"] = stable_baselines3.__version__
    except ImportError:
        pass
    out.update({p: version(p) for p in ("mujoco", "scipy")})
    out.update(machine=platform.machine(), macOS=platform.mac_ver()[0],
               hardware=os.getenv("RL_HARDWARE", platform.machine()))
    return out


def agent_settings(agent):
    """Every setting of an agent of the library that the results depend on, read from the agent itself."""
    pol = agent.policy
    return {"algorithm": type(agent).__name__, "learning_rate": float(agent.learning_rate), "gamma": agent.gamma,
            "tau": agent.tau, "batch_size": agent.batch_size, "buffer_size": agent.buffer_size,
            "learning_starts": agent.learning_starts, "train_freq": agent.train_freq.frequency,
            "gradient_steps": agent.gradient_steps, "policy_delay": agent.policy_delay,
            "n_critics": pol.critic.n_critics, "hidden": list(pol.net_arch),
            "action_noise": repr(agent.action_noise), "target_policy_noise": agent.target_policy_noise,
            "target_noise_clip": agent.target_noise_clip, "n_steps": agent.n_steps,
            "activation": pol.activation_fn.__name__, "optimiser": pol.optimizer_class.__name__,
            "replay_buffer": agent.replay_buffer_class.__name__, "device": str(agent.device)}


def completed(name, folder=Path(".")):
    """The one complete attempt for a run, if present."""
    configs = folder / "configs"
    paths = [configs / f"{name}.json", *configs.glob(f"{name}_retry*.json")]
    runs = [p.stem for p in paths if p.exists() and json.loads(p.read_text())["settings"]["status"] == "complete"]
    if len(runs) > 1:
        raise ValueError(f"Multiple complete runs for {name}")
    return runs[0] if runs else None


def new_attempt(name, folder=Path(".")):
    """A distinct name for each technical retry. A complete run is kept."""
    for d in ("configs", "results/raw"):
        (folder / d).mkdir(parents=True, exist_ok=True)
    if completed(name, folder):
        raise FileExistsError(f"Already completed: {name}")
    if (folder / "configs" / f"{name}.json").exists() or (folder / "results/raw" / f"{name}.csv").exists():
        return f"{name}_retry{time.time_ns()}"
    return name


def save_config(method, seed, settings, seconds, source):
    """The settings, versions and elapsed seconds for one attempt, as in Lab 8."""
    config = {"method": method, "seed": seed, "settings": settings, "seconds": round(float(seconds), 3),
              "source": source, "versions": versions(), "date": time.strftime("%Y-%m-%d %H:%M")}
    path = Path(settings["folder"], "configs", settings["name"] + ".json")
    with path.open("x") as f:
        json.dump(config, f, indent=2)

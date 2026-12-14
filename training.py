# Training settings and run records, adapted from Lab 8.
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
FULL = 1024000
HOPPER = "Hopper-v5"
SEEDS = range(5)


def make_agent(method, seed, env_id):
    from stable_baselines3 import A2C, PPO
    algo = {"PPO": PPO, "A2C": A2C}[method]
    return algo("MlpPolicy", env_id, seed=seed, device="cpu")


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
    out.update({p: version(p) for p in ("mujoco", "scipy", "pandas", "matplotlib")})
    out.update(machine=platform.machine(), macOS=platform.mac_ver()[0],
               hardware=os.getenv("RL_HARDWARE", platform.machine()))
    return out


def agent_settings(agent):
    """The actual SB3 on-policy settings for the run configuration."""
    p = agent.policy
    settings = dict(algorithm=type(agent).__name__, policy=type(p).__name__, hidden=p.net_arch,
                    activation=p.activation_fn.__name__, optimiser=type(p.optimizer).__name__,
                    optimiser_settings=p.optimizer.defaults, rollout_buffer=type(agent.rollout_buffer).__name__,
                    device=str(agent.device), initial_log_std=p.log_std_init, ortho_init=p.ortho_init,
                    environments=agent.n_envs, distribution=type(p.action_dist).__name__)
    for key in ("learning_rate", "n_steps", "batch_size", "n_epochs", "gamma", "gae_lambda", "clip_range",
                "clip_range_vf", "normalize_advantage", "ent_coef", "vf_coef", "max_grad_norm", "use_sde",
                "sde_sample_freq", "target_kl"):
        if hasattr(agent, key):
            x = getattr(agent, key)
            settings[key] = x(1.0) if callable(x) else x
    return settings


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
    # Prepare the whole record before making it visible to the queue.
    record = json.dumps(config, indent=2)
    with path.open("x") as f:
        f.write(record)

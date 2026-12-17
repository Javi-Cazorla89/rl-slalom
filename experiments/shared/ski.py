"""Run one policy on CPU and keep its course-level records and configuration."""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from slalom import Slalom, VIEWS, GRIP, RADIUS, BRAKE, DT, SUBSTEPS, ANGLE, FRICTION, DRAG, GATES, EDGE, LIMIT
from training import agent_settings, new_attempt, save_config

RAW = Path("results/raw")
MODELS = Path("models")
PILOT = 204800
BUDGET = 1024000
EVERY = 51200
DEVELOPMENT = range(5000, 5020)
WORKERS = 8


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_skier(view, seed):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    env = DummyVecEnv([lambda j=j: Slalom(view, WORKERS * seed + j) for j in range(WORKERS)])
    return PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=256, batch_size=64, n_epochs=10,
               learning_rate=0.0003, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
               policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.7))


def weights(agent):
    """The two tanh layers and linear output of the deterministic PPO actor."""
    p = agent.policy
    return [(x.weight.detach().numpy().copy(), x.bias.detach().numpy().copy())
            for x in [p.mlp_extractor.policy_net[0], p.mlp_extractor.policy_net[2], p.action_net]]


def command(layers, obs):
    for w, b in layers[:-1]:
        obs = np.tanh(w @ obs + b)
    w, b = layers[-1]
    return np.clip(w @ obs + b, -1, 1)


def development(view, agent):
    """Completion and mean gates on small, fixed development banks."""
    env = Slalom(view)
    layers = weights(agent)
    scores = []
    for bank in ("standard", "rhythm"):
        passed = []
        for seed in DEVELOPMENT:
            obs, _ = env.reset(seed=seed, options=dict(bank=bank))
            while True:
                obs, _, done, _, info = env.step(command(layers, obs))
                if done:
                    passed.append(info["passed"])
                    break
        scores.extend([np.mean(passed), 100 * passed.count(GATES) / len(passed)])
    return scores


def train_and_test(view, seed, pilot=False, check=False):
    torch.set_num_threads(1)
    stage = "check" if check else "pilot" if pilot else "ski"
    steps = 2048 if check else PILOT if pilot else BUDGET
    name = new_attempt(f"{stage}_{view}_seed{seed}")
    MODELS.mkdir(exist_ok=True)
    Path("work").mkdir(exist_ok=True)
    protocol = "DEVELOPMENT.md" if pilot or check else "PROTOCOL.md"
    settings = dict(name=name, folder=".", experiment=stage, regime=view, steps=steps,
                    test_every=min(steps, EVERY), test_seeds=list(DEVELOPMENT), status="interrupted",
                    slope=ANGLE, friction=FRICTION, drag=DRAG, grip=GRIP, radius=RADIUS, brake=BRAKE,
                    dt=DT, substeps=SUBSTEPS, gates=GATES, edge=EDGE, limit=LIMIT, threads=1,
                    initial_speed=14., log_std_init=-0.7, training_bank="standard",
                    streams=[WORKERS * seed + j for j in range(WORKERS)],
                    protocol_sha256=digest(protocol), dynamics_sha256=digest("slalom.py"), train_sha256=digest("ski.py"))
    t0 = time.perf_counter()
    agent = None
    try:
        agent = make_skier(view, seed)
        settings.update(agent_settings(agent))
        with (RAW / f"{name}.csv").open("x") as f:
            print("step,seconds,episodes,standard_gates,standard_finish,rhythm_gates,rhythm_finish", file=f)
            while agent.num_timesteps < steps:
                agent.learn(min(EVERY, steps), reset_num_timesteps=False, progress_bar=False)
                scores = development(view, agent)
                elapsed = round(time.perf_counter() - t0, 2)
                counts = agent.get_env().get_attr("episode")
                print(agent.num_timesteps, elapsed, sum(counts), *scores, sep=",", file=f, flush=True)
                print(name, agent.num_timesteps, elapsed, *scores, flush=True)
        agent.save(MODELS / f"{name}.zip")
        settings.update(episodes_by_stream=counts, model_sha256=digest(MODELS / f"{name}.zip"), status="complete")
    except (Exception, KeyboardInterrupt) as error:
        settings["error"] = repr(error)
        raise
    finally:
        settings["steps_done"] = agent.num_timesteps if agent else 0
        if agent:
            agent.get_env().close()
        save_config("PPO", seed, settings, time.perf_counter() - t0, stage)
    return name


if __name__ == "__main__":
    stage, view, s = sys.argv[1:]
    if view not in VIEWS or stage not in ("pilot", "ski"):
        sys.exit("Usage: python ski.py {pilot,ski} {P1,Pbit,P2,P3} seed")
    train_and_test(view, int(s), pilot=stage == "pilot")

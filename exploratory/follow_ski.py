"""Matched PPO training for the spacing, speed and grip studies."""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from gymnasium import spaces

from ski import BUDGET, EVERY, WORKERS, RAW, MODELS, digest
from slalom import Slalom, course, GRAVITY, SLIDE, DRAG, BRAKE, GRIP, RADIUS, DT, SUBSTEPS, GATES, EDGE, LIMIT
from training import agent_settings, new_attempt, save_config, completed

SEEDS = range(100, 120)
VIEWS = {"1": "P1", "Bit": "Pbit", "2": "P2"}
PREVIEW = tuple(group + v for group in ("base", "mix", "pace") for v in VIEWS)
ARMS = PREVIEW + ("fixedSeen", "randBlind", "randSeen")
SOURCES = ("FOLLOWUP.md", "follow_ski.py", "slalom.py", "training.py", "ski.py")


def design(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    view = next((v for suffix, v in VIEWS.items() if arm.endswith(suffix)), "P2")
    return dict(view=view, mixed=not arm.startswith("base"), target=arm.startswith("pace"),
                random_grip=arm.startswith("rand"), shown=arm.endswith("Seen"))


def shorten(gates):
    return [(x, y - 7 * (i - i // 3), w) for i, (x, y, w) in enumerate(gates)]


def feedback(vy, pace):
    """Brake action for a desired downhill speed in m/s, as in slalom.pursuit."""
    fraction = (GRAVITY - SLIDE - DRAG * vy * vy + 2 * (vy - pace)) / BRAKE
    return 2 * min(1., max(0., fraction)) - 1


class FollowSlalom(Slalom):
    """PPO sees one extra grip slot. The simulator still receives physical steering and brake commands."""
    def __init__(self, arm, stream=0):
        self.arm = arm
        self.factors = design(arm)
        super().__init__(self.factors["view"], stream)
        self.observation_space = spaces.Box(-np.inf, np.inf, (19,), dtype=np.float32)
        self.short_count = 0

    def reset(self, *, seed=None, options=None):
        if options is None:
            seed = 2000000000 + 1000000 * self.stream + self.episode
            self.episode += 1
            gates = course(seed)
            rng = np.random.default_rng([seed, 713])
            if rng.random() < .5 and self.factors["mixed"]:
                gates = shorten(gates)
                self.short_count += 1
            grip = float(rng.uniform(9.5, GRIP)) if self.factors["random_grip"] else GRIP
            options = dict(gates=gates, grip=grip)
        return super().reset(seed=seed, options=options)

    def observe(self):
        obs = np.empty(19, dtype=np.float32)
        obs[:18] = super().observe()
        obs[18] = self.grip / GRIP if self.factors["shown"] else 0.
        return obs

    def step(self, action):
        if self.factors["target"]:
            action = (action[0], feedback(self.state[3], 15 + 5 * float(action[1])))
        return super().step(action)


def agent_for(arm, seed):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from stable_baselines3.common.monitor import Monitor
    env = DummyVecEnv([lambda j=j: Monitor(FollowSlalom(arm, WORKERS * seed + j)) for j in range(WORKERS)])
    return PPO("MlpPolicy", env, seed=seed, device="cpu", n_steps=256, batch_size=64, n_epochs=10,
               learning_rate=0.0003, gamma=0.99, gae_lambda=0.95, clip_range=0.2,
               policy_kwargs=dict(net_arch=[64, 64], log_std_init=-0.7))


def config(name):
    return json.loads(Path("configs", name + ".json").read_text())["settings"]


def hashes():
    return {f: digest(f) for f in SOURCES}


def train(arm, seed, check=False):
    torch.set_num_threads(1)
    stage = "tiny" if check else "follow"
    name = new_attempt(f"{stage}_{arm}_seed{seed}")
    MODELS.mkdir(exist_ok=True)
    total = 2048 if check else BUDGET
    every = min(total, EVERY)
    s = dict(name=name, folder=".", status="interrupted", experiment=stage, regime=arm, design=design(arm),
             inputs=19, steps=total, record_every=every, monitor_window=100, threads=1, initial_speed=14., dt=DT, substeps=SUBSTEPS,
             gravity=GRAVITY, slide=SLIDE, drag=DRAG, grip=GRIP, radius=RADIUS, brake=BRAKE,
             gates=GATES, edge=EDGE, limit=LIMIT, random_range=[9.5, GRIP], mixing_probability=.5,
             streams=list(range(WORKERS * seed, WORKERS * (seed + 1))), checksums=hashes(),
             test_schedule="Final model only. Development 710000-710063. Tests 700000-700399, pairs 720000-720199.")
    t0 = time.perf_counter()
    agent = None
    try:
        agent = agent_for(arm, seed)
        s.update(agent_settings(agent))
        env = agent.get_env()
        with (RAW / (name + ".csv")).open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "seconds", "resets", "short_resets", "mean_ep_reward", "mean_ep_length"])
            while agent.num_timesteps < total:
                agent.learn(every, reset_num_timesteps=False, progress_bar=False)
                elapsed = round(time.perf_counter() - t0, 2)
                counts = env.get_attr("episode")
                short = env.get_attr("short_count")
                recent = list(agent.ep_info_buffer)
                if not recent:
                    raise RuntimeError("Missing monitor episode summaries")
                stats = [float(np.mean([row[key] for row in recent])) for key in ("r", "l")]
                w.writerow([agent.num_timesteps, elapsed, sum(counts), sum(short), *stats])
                f.flush()
                print(f"{name} {agent.num_timesteps}/{total} {elapsed}s", flush=True)
        assert agent.num_timesteps == total
        agent.save(MODELS / (name + ".zip"))
        s.update(status="complete", episodes_by_stream=counts, short_by_stream=short,
                 model_sha256=digest(MODELS / (name + ".zip")))
    except (Exception, KeyboardInterrupt) as error:
        s["error"] = repr(error)
        raise
    finally:
        s["steps_done"] = agent.num_timesteps if agent else 0
        if agent:
            agent.get_env().close()
        save_config("PPO", seed, s, time.perf_counter() - t0, stage)
    return name


if __name__ == "__main__":
    arm, seed = sys.argv[1:]
    if int(seed) not in SEEDS:
        sys.exit("Use a follow-up seed from 100 to 119")
    train(arm, int(seed))

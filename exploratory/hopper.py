# Scaled reproduction of Schulman et al. (2017), Figure 3.
import csv
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from training import FULL, HOPPER, SEEDS, agent_settings, make_agent, new_attempt, save_config

METHODS = ("PPO", "A2C")
TEST_SEEDS = range(3000, 3010)
TEST_EVERY = 20480                   # a multiple of both rollout lengths
ACTION_OFFSET = 30000                # random actions have a separate stream from the reset


def evaluate(agent, env, seeds):
    """Undiscounted return, length and end flags for each fixed start. None gives the random baseline."""
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        if agent is None:
            env.action_space.seed(ACTION_OFFSET + seed)
        total, length = 0.0, 0
        while True:
            if agent is None:
                action = env.action_space.sample()
            else:
                action, _ = agent.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            length += 1
            if terminated or truncated:
                break
        if not np.isfinite(total):
            raise ValueError(f"Non-finite return for reset seed {seed}")
        rows.append((seed, total, length, terminated, truncated))
    return rows


# ---------------------------------------------------------------- the run records, adapted from Lab 8
def save_run(method, seed, steps, scores, settings, seconds, source="hopper"):
    """Writes one row per test episode and a configuration for this attempt."""
    name = settings["name"]
    folder = Path(settings["folder"])
    with (folder / "results/raw" / f"{name}.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "step", "reset_seed", "return", "length", "terminated", "truncated"])
        for s, rows in zip(steps, scores):
            for row in rows:
                w.writerow([method, seed, s, *row])
    save_config(method, seed, settings, seconds, source)
    return name


def train_and_test(method, seed, check_folder=None):
    """Trains one Hopper policy, or scores random actions once. Short checks use different starts and files."""
    torch.set_num_threads(1)
    check = check_folder is not None
    folder = Path(check_folder) if check else Path(".")
    name = new_attempt(f"hopper_{method}_seed{seed}", folder)

    seeds = range(2000, 2003) if check else TEST_SEEDS
    every, budget = (10240, 10240) if check else (TEST_EVERY, FULL)
    random = method == "random"
    settings = dict(name=name, folder=str(folder), experiment="hopper", regime=method, env_id=HOPPER,
                    steps=0 if random else budget, test_every=None if random else every, test_seeds=list(seeds),
                    threads=torch.get_num_threads(), deterministic=not random, status="interrupted")
    t0 = time.perf_counter()
    agent, env = None, None
    steps, scores = [], []
    try:
        env = gym.make(HOPPER)
        settings["limit"] = env.spec.max_episode_steps
        if random:
            settings["action_seeds"] = [ACTION_OFFSET + s for s in seeds]
            scores.append(evaluate(None, env, seeds))
            steps.append(0)
        else:
            agent = make_agent(method, seed, HOPPER)
            settings.update(agent_settings(agent))
            while agent.num_timesteps < budget:
                agent.learn(every, reset_num_timesteps=False)
                scores.append(evaluate(agent, env, seeds))
                steps.append(agent.num_timesteps)
                print(name, agent.num_timesteps, round(time.perf_counter() - t0, 1), flush=True)
        settings["status"] = "complete"
    except (Exception, KeyboardInterrupt) as error:
        settings["error"] = type(error).__name__
        raise
    finally:
        settings["steps_done"] = agent.num_timesteps if agent is not None else 0
        if agent is not None:
            agent.get_env().close()
        if env is not None:
            env.close()
        save_run(method, seed, steps, scores, settings, time.perf_counter() - t0, "check" if check else "hopper")
    return name


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        folder = Path("results/checks") / str(time.time_ns())
        for method in (*METHODS, "random"):
            train_and_test(method, 42, folder)
        print(folder)
    elif sys.argv[1:] == ["random"]:
        print(train_and_test("random", TEST_SEEDS.start))
    elif len(sys.argv) == 3 and sys.argv[1] in METHODS and sys.argv[2] in map(str, SEEDS):
        print(train_and_test(sys.argv[1], int(sys.argv[2])))
    else:
        sys.exit("Usage: python hopper.py check | random | {PPO,A2C} {0,1,2,3,4}")

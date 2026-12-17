"""Fresh matched TD3 training for the turn direction study."""
import sys
import time

import numpy as np
import torch

from ski import RAW, MODELS, BUDGET, digest
from slalom import Slalom
from training import new_attempt, save_config
from sign_eval import DESIGN, hashes, members


def train(view, seed, check=False):
    from stable_baselines3 import TD3
    from stable_baselines3.common.noise import NormalActionNoise
    torch.set_num_threads(1)
    if not check and (view, seed) not in members():
        raise ValueError("Unknown view or seed")
    stage = "checksign" if check else "sign"
    name = new_attempt(f"{stage}_{view}_seed{seed}")
    MODELS.mkdir(exist_ok=True)
    env = Slalom(view, seed * 8)
    steps = 1280 if check else DESIGN["steps"]
    assert BUDGET == DESIGN["steps"]
    settings = dict(name=name, folder=".", experiment=stage, regime=view, steps=steps,
                    threads=1, training_bank="standard", test_schedule=DESIGN, stream=8 * seed,
                    dynamics_sha256=digest("slalom.py"), train_sha256=digest("sign_td3.py"),
                    checksums=hashes(), status="interrupted")
    t0 = time.perf_counter()
    agent = None
    try:
        noise = NormalActionNoise(mean=np.zeros(2), sigma=0.15 * np.ones(2))
        agent = TD3("MlpPolicy", env, policy_kwargs=dict(net_arch=[64, 64]), learning_starts=1000,
                    action_noise=noise, seed=seed, device="cpu")
        p = agent.policy
        settings.update(algorithm="TD3", learning_rate=agent.learning_rate, gamma=agent.gamma, tau=agent.tau,
                        batch_size=agent.batch_size, buffer_size=agent.buffer_size, learning_starts=agent.learning_starts,
                        train_freq=agent.train_freq.frequency, gradient_steps=agent.gradient_steps,
                        policy_delay=agent.policy_delay, n_critics=p.critic.n_critics, hidden=p.net_arch,
                        action_noise=repr(noise), target_policy_noise=agent.target_policy_noise,
                        target_noise_clip=agent.target_noise_clip, n_steps=agent.n_steps,
                        activation=p.activation_fn.__name__, optimiser=p.optimizer_class.__name__,
                        optimiser_settings=agent.actor.optimizer.defaults, policy=type(p).__name__,
                        replay_buffer=agent.replay_buffer_class.__name__, device=str(agent.device))
        with (RAW / f"{name}.csv").open("x") as f:
            print("step,seconds,episodes", file=f)
            while agent.num_timesteps < steps:
                agent.learn(min(steps, 51200), reset_num_timesteps=False)
                seconds = round(time.perf_counter() - t0, 2)
                print(agent.num_timesteps, seconds, env.episode, sep=",", file=f, flush=True)
                print(name, agent.num_timesteps, seconds, flush=True)
        agent.save(MODELS / f"{name}.zip")
        settings.update(status="complete", raw_sha256=digest(RAW / f"{name}.csv"),
                        model_sha256=digest(MODELS / f"{name}.zip"))
    except (Exception, KeyboardInterrupt) as error:
        settings["error"] = repr(error)
        raise
    finally:
        settings["steps_done"] = agent.num_timesteps if agent else 0
        env.close()
        save_config("TD3", seed, settings, time.perf_counter() - t0, stage)


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]))

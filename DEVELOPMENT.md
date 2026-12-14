# Development runs, 14 December 2026

Use separate seeds 70–72, 204,800 training steps per pilot and a small common bank of
development starts (5000–5019 per layout). Check progress at 51,200-step intervals.
PPO with eight sequential environments in one process, 256 decisions per environment per rollout.
The simulator uses a synthetic 18 degree slope, 14 m/s initial speed and ten finite gates.
Keep training on the standard layout. Inspect held-out development layouts for learnability,
stopping, speed and steering. The pilots may overlap Hopper training. Exclude pilots from final tests.

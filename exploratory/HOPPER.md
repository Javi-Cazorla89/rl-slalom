# Scaled comparison of clipped PPO and A2C

14 December 2026, before data collection. Target the Hopper learning curves in Schulman et al.
(2017), section 6.2, Figure 3 (https://arxiv.org/pdf/1707.06347). Check whether clipped PPO
improves more than A2C and whether both outperform random control. Keep the results either way.
Use Hopper-v5 instead of v1, SB3 2.9.2 MlpPolicy implementations with library defaults, CPU,
one thread, five paired training seeds 0–4 and 1,024,000 steps. This rounds one million to a
multiple of both rollout lengths. Different optimisers and update budgets are part of these
implementations. Evaluate every 20,480 steps after updating on a complete rollout. Average
undiscounted returns on ten separate deterministic tests with seeds 3000–3009. Use the same
resets for the random baseline with action seeds 33000–33009. Compare final return and the
mean over the last five evaluations. Show paired differences with 95% percentile bootstrap
intervals across training seeds (10,000 resamples, seed 0). Keep every attempt and all seeds.

# How much preview does a slalom policy need?

14 December 2026. Recorded after inspecting early development runs and reference feasibility,
before main ski training. Pilot seeds 70–72, development courses 5000–5019 and software checks
are excluded from the final analysis. See DEVELOPMENT.md and HOPPER.md for the two earlier stages.

## Design

An inclined-plane point mass receives continuous steering and braking commands every 0.1 s.
Positions and velocities are in metres and seconds. Use ten 0.01 s substeps. The synthetic slope
is 18 degrees, gravity 9.81, sliding friction 0.04, quadratic drag coefficient per unit mass
0.0055 per metre. Turning is bounded by a 7 m radius and a shared turning/braking acceleration
budget of 13 m/s². Maximum braking is 6 m/s². A rotation of the velocity preserves speed.
The downhill axis is positive y, skier's right is positive x. Start at 14 m/s. End at the first
miss, boundary departure (|x| > 22 m or nonpositive downhill velocity), final crossing or
30-second deadline. Remaining time is recoverable from the observation. Interpolate crossings.

Use standard training layouts from slalom.py with 10 gates, 19–24 m gaps, offsets of 2.5–5.8 m
(65% on the first), half widths 1.8–2.3 m and a 78% chance of reversal before enforcing
the course bounds. Reward 0.12 per metre downhill minus 0.06 per control step, 2 minus 0.35
times absolute crossing offset for a cleared gate, minus absolute offset capped at 8 on a miss,
and an extra 10 on finishing or −20 for failure. This learning objective values progress and
accuracy as well as time. Rank policies on held-out completion, not cumulative shaped reward.

Compare four PPO actors with 18 inputs each. P1 sees motion, progress and current gate.
Pbit also knows the sign of the next lateral displacement. P2 additionally knows that gate's
relative geometry. P3 adds a third gate. Zero-filled unused slots and strictly positive
visible widths identify absent gates. No course ID enters the policy. The P1 estimate of
lateral miss uses only current velocity and position. The hidden course makes control
partially observable. A point-mass controller with a preview cue is no model of human gaze.

## Training and test schedule

Use SB3 2.9.2, CPU, one thread per process, PPO MlpPolicy, 64/64 tanh, Adam 0.0003,
initial log SD −0.7, eight synchronous environments, 256 decisions each per rollout,
64 samples per minibatch, ten epochs, discount 0.99, GAE 0.95 and clipping 0.2.
Use defaults otherwise and save the actual configuration. Train every view on seeds 0–19
for exactly 1,024,000 interactions. Fixed development checks every 51,200 steps,
no early stopping or model selection. First resets use training seed plus environment index,
then a deterministic per-stream sequence by episode number. Faster failures may see more resets.
Save the counts. Complete the whole primary batch before looking at final ski scores.

Evaluate the frozen deterministic policies using the saved actor weights. Also evaluate
random actions, a centre-pursuit rule and a two-gate rule (both at nominal pace 12 m/s).
Generate the course manifest before training. Accept only layouts with a successful reference
rollout at a pace from the fixed list in courses.py. This conditions conclusions on the
reference's capability. Use 200 standard courses starting at seed 100000 and 200 rhythm
courses starting at 200000 (50% reversal probability and six shorter 12–17 m gaps).
Repeat rhythm courses under grip 9.5 m/s² and separately with 17 m/s entry speed.

Primary prediction is higher completion on rhythm courses for P2 than P1. Compute percentage
points within policy over 200 starts and subtract within training seed. Report the mean,
all 20 paired differences and 95% percentile bootstrap intervals (10,000 resamples of seed
pairs, RNG seed 0). An interval wholly positive supports this prediction. One wholly negative
favours P1. Otherwise report uncertainty. Fixed-course inference is primary. Independently
resample paired seeds and paired courses as a sensitivity check.

Secondary comparisons are P2 minus Pbit and P3 minus P2. For the former compare effects
between the upper and lower halves of maximum absolute lateral offset divided by gate spacing,
split at the rhythm bank median. Report effects, matched completion, time differences on joint
finishes with denominators, gates, and all-course loss (seconds with failure valued at twice
the deadline, sensitivity at one deadline). These comparisons and interventions are descriptive,
with unadjusted intervals. Do not rank controllers by conditional speed alone.

## Probes

For 100 seeds starting at 300000 compare three possible two-gate continuations. Same first
gate at 20 m. Reverse the second gate's side, or change its distance from 15 to 23 m on
the same side. At 0.7 s even unresisted downhill acceleration from entry cannot cover 20 m.
Measure heading in degrees at 0.7 s, signed towards the original turn for opposite-side
contrasts, and absolute heading change for same-side geometry. Show completion separately.
P1 must have identical early commands across continuations and Pbit on the same-side pair.
Reverse Pbit's first cue for a whole approach. For one cue correct with probability p,
independent of layout, expected completion is p times correct plus (1−p) times reversed
completion. This is a short diagnostic trial, not a model of many errors during a race.

After the primary study, repeat P1 versus P2 as a secondary robustness check with SB3 TD3
on 10 new paired seeds 30–39. Same budget and courses, 64/64 ReLU, Gaussian exploration
SD 0.15, Adam 0.001, 256 batch, 1,000 initial random steps, all other settings logged.
Compare preview effects within algorithm. Do not claim equal tuning or superiority across algorithms.

Keep all attempts. Retry only technical failures with unchanged settings under a new ID.
No incomplete pair enters a complete-study claim. Retain versions, checksums and hardware.

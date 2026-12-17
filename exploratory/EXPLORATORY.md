# How much of the next turn must a skier see?

Two courses start with the same gate. On one, the next gate lies to the left. On the other, it lies to the right.
Can a controller use this information before it crosses the first gate, and does that improve its chance of finishing?

## Where to run these older programs

For the TD3 paper, use the [main guide](../README.md). These instructions document earlier work.
To inspect the scripts in their original layout, follow [the preparation step](../docs/running.md#inspect-individual-programs).
Run the commands below from `work/study/`. Use the copy of `Status.command` in that directory.
The viewer needs model weights from the exploratory experiments. The release includes the template only.
The optional queues described here train agents. They have no role in verifying the paper.

## Watch a run

Open `work/Slalom.html` in a browser. The file works offline. Use **Restart** and **Play** to watch the start,
drag the time slider or choose quarter speed. Select two controllers and change the layout, grip or entry speed.
The opening example is rhythm course 16, chosen to make the separation between the two pilot lines visible.
These 24 demonstration starts per condition are separate from all scored courses.

The viewer replays trajectories from the Python simulator. Steering, braking and speed come from those runs.
The footer shows the model cohort. Initially it uses development seed 70. After all 80 PPO policies have
trained, the queue rebuilds the viewer using main seed 0. Reload the page to see the new version.
The HTML template alone contains no trajectories. Run `python dashboard.py` to build it with local models.

## Check progress

On the project Mac, open `Status.command` or use the following commands in this directory.

```sh
conda activate rl-cw
python overnight.py status
tail -n 5 work/hopper.log
tail -n 5 work/overnight.log
```

The status counts completed runs. The logs show progress within a run. The separate reference checks
and three fixed comparison controllers are excluded from these counters.

| Stage | Work |
| --- | --- |
| hopper | Five paired PPO and A2C seeds on Hopper-v5 |
| pilot | Four PPO views on three development seeds |
| ski | Four PPO views on 20 fresh paired seeds |
| eval | Frozen PPO policies on all test conditions, including the cue intervention |
| td3 | One- and two-gate TD3 on ten further paired seeds |
| cross | Frozen TD3 policies under the same test conditions |

Keep the laptop plugged in with the lid open. On macOS, caffeinate blocks idle sleep while the queue runs.
A logout or restart can interrupt it. The launcher waits between jobs below 30% on battery and stops below
2 GiB free disk space. Check the latest log and matching `.err` file if the counters stop changing.
The last line of a successful overnight log reads `Study complete`.

## Run or resume

Use the pinned Python 3.11 environment in [requirements.txt](../requirements.txt). For a clean replication start
with source files only in a fresh directory. For recovery retain the entire local run directory, including
models. Never start a second queue while jobs are active. A fresh start or a restart after interruption uses

```sh
conda activate rl-cw
caffeinate -i python -u overnight.py run
```

On Linux omit `caffeinate -i`. Each training job uses one CPU thread. The main queue runs two jobs at a time.
The initial Mac launch ran the development pilots in a third slot alongside the benchmark and used
`overnight.py wait` to join those jobs. A normal restart runs the benchmark and pilots in sequence.
Completed configurations are skipped. A technical retry restarts the affected seed with a new filename.
Partial attempts remain on disk. Completed training records require their matching local models for fresh
evaluation. Model archives stay local. Keep previous runs separate from clean replications.

## Experiment

The skier is a point mass on a synthetic 18° plane. Gravity accelerates it downhill. Sliding resistance,
quadratic drag and braking remove speed. A turn rotates velocity subject to a radius constraint and a grip
budget shared with braking. Every 0.1 s the controller chooses steering and braking. Ten internal steps resolve
that interval. A crossing outside the opening ends the run. The simulator interpolates crossings between steps.

| Policy | Available course information |
| --- | --- |
| P1 | Current gate |
| Pbit | Current gate and the direction of the next turn |
| P2 | Current and second gates, including their spacing, lateral offset and widths |
| P3 | Current and following two gates |

The exploratory report generates the gate diagram at `figures/preview.png`.

Blue gates are visible at entry. Grey gates are hidden. The orange arrow is the single direction cue.
The dotted line shows the reference trajectory for context and is never a policy input.

The policy architecture, action space and training budget are fixed within each algorithm. The 18 inputs
reserve the same slots for every view. The extra slots are zero when unavailable. The prespecified primary
comparison is P2 minus P1 completion on unseen rhythm-change layouts, paired over training seeds. Fixed
development checks monitor training. The final model always comes from the last update.

See [the benchmark](HOPPER.md), [development design](DEVELOPMENT.md) and [full protocol](../experiments/initial/PROTOCOL.md).
The benchmark is a scaled comparison using current implementations. The main protocol was recorded locally
after early development and before the main training batch. Its checksums are saved with the runs.

## Rebuild outputs

Run each command after its inputs are available. Tables are written to `tables/` as Markdown and LaTeX,
figures to `figures/` as PDF and PNG. Results come from `results/raw/` and `configs/`.

| Command | Output |
| --- | --- |
| `python courses.py` | Generate the fixed manifest once, or check its bank sizes |
| `python validation.py` | Reference trajectories, finish checks and sensitivity to a halved integration step |
| `python overview.py` | Observation diagram using the saved reference trajectory |
| `python hopper_results.py` | Benchmark curves, final returns and last-five averages |
| `python development_results.py` | Development curves with one standard deviation across seeds and final means |
| `python report.py` | Main results and, once complete, the secondary TD3 results |
| `python dashboard.py` | Interactive local replay with the available cohort |

Start with `tables/eval_primary.md`, `tables/eval_pairs.md` and `figures/eval_finish.png`.
The paired approach figure shows training seed 0 on the first two opposite-side continuations.
Solid lines show the original design, dashed lines the reversal, and the vertical marker denotes 0.7 s.
The difficulty scatter shows one point per training seed with at least one finish in a stratum.
Use the joint-finish counts and all-start losses in the contrast table alongside conditional times.
The cue reliability curve is an expectation for one possibly wrong direction cue held through an approach.

## Interpretation and limits

- The model omits ski edges, body mechanics, snow deformation and real course calibration. Conclusions concern
  preview under these simulated dynamics. The integration checks test numerical stability for a reference controller.
- The pace search certifies feasible layouts. A fixed pace is used for the reported comparison controllers.
  They know the physical grip parameter, which the learned policies must infer from motion on reduced grip.
- Training uses a shaped reward. Evaluation prioritises completion. The policies can trade speed for accuracy.
  Equal numbers of interactions can expose policies to different numbers of episodes.
- The course generator imposes lateral bounds and turn patterns. A one-gate controller can exploit those regularities.
  Matched two-gate probes isolate sensitivity to a changed future. They are shorter than training courses.
- The development runs help assess learnability. Keep them separate from the final comparisons and report uncertainty
  across training seeds. Repeated courses for a single policy are correlated.

## Five follow-up experiments

The [follow-up design](FOLLOWUP.md) uses new training seeds and evaluation layouts. It covers spacing,
adaptive speed control, direction versus geometry, grip information and a geometry-aware reference.
The original queue and the follow-up are separate. The Mac status shortcut shows both.

```sh
conda activate rl-cw
python follow_queue.py status
tail -n 5 work/follow_queue.log
```

For a clean run or to resume a stopped queue on macOS, use `caffeinate -i python -u follow_queue.py run`
in the project directory. Alternatively use `python background.py follow_queue` to submit a one-off
background run in the current Mac login session. Start only one. On Linux use
`python -u follow_queue.py run`. The queue checks its own lock and uses one worker during the original
two-worker study, then two workers. Do not edit the study scripts during training. A completed training
record must match both its model and the study code to resume. Each model starts from its original seed
after a technical interruption, keeping the partial attempt. The first base1 run on seed 100 was stopped
because the vector environments lacked an episode monitor. Its retry uses the same PPO settings.

Every 51,200 training steps, the follow-up CSV records the mean undiscounted return (`mean_ep_reward`)
and mean number of control steps (`mean_ep_length`) over the latest 100 completed episodes across all
eight environments. The reset counts are cumulative. Use the final policy on held-out courses to assess
completion.

| Stage | What the counter includes |
| --- | --- |
| train | 12 training conditions on 20 seeds, 240 policies |
| dev | 40 policy evaluations and one fixed-rule evaluation, followed by one shared selection |
| test | 240 policy evaluations and one fixed-rule evaluation, including swaps and paired probes |

The study chooses settings by development loss and saves them in the selection CSV and configuration
before testing. Report generation runs automatically after all evaluations. For a results-only rebuild,
run `python follow_report.py` from the directory with source files, configurations and raw records.
It checks the selection inputs, expected layout IDs, study checksums and paired records.
Successful completion prints `Follow-up complete` to the queue log.

| Where to look | Contents |
| --- | --- |
| `tables/follow_main.md` | Five headline contrasts, including the primary spacing effect |
| `tables/follow_scores.md`, `tables/follow_behaviour.md` | Completion, losses, gate progress and actions |
| `tables/follow_pairs.md`, `tables/follow_joint.md`, `tables/follow_seeds.csv` | Paired effects, joint-finish denominators and training-seed differences |
| `tables/follow_probes.md`, `tables/follow_probe_pairs.md` | Matched same-direction approaches and short-gap effects |
| `tables/follow_selection.md` | All development candidates and selected parameters |
| `figures/follow_spacing_grip.png`, `figures/follow_pacing.png` | Spacing and grip effects, and loss by controller |

A controller ending in True uses actual grip for steering. The corresponding unmarked hand rule assumes
nominal grip. The named mix2 and pace2 rows always contain the original network outputs. Direct and
adaptive rows use the development-selected offsets. Base14 and mix14 use a common fixed brake.
Bands and vertical intervals in the spacing and grip plots resample training seeds. In the pacing plot
small points represent training seeds and diamonds represent means. Each fixed rule contributes one
deterministic run per layout. Check failure reasons and results on reduced grip before generalising.

The `follow_compute` table sums completed training time across workers and reports exposure by arm.
To inspect the original PPO and TD3 studies side by side once both are complete, run
`python preview_check.py`. This checks the matched test records, model identifiers and configurations,
then creates `tables/preview_check.md`, `tables/preview_behaviour.md`, `tables/preview_seeds.md` and
`figures/preview_check.png` with a PDF copy. Each line in a panel connects the one- and two-gate
policies for one training seed. The two algorithms use different seed sets.

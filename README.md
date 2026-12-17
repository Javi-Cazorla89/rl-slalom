# Looking ahead in simulated slalom with TD3

**[Release slalom-v8](https://github.com/Javi-Cazorla89/rl-slalom/tree/slalom-v8)** · [Analysis files](replication/outputs) · [Direction design](sign_design.json)

A synthetic slalom course has ten finite openings. A controller chooses continuous steering and braking. The
question is whether a policy can prepare the next turn from its direction alone, and whether the answer changes
with the time available to turn.

**Start with the stored results.** The TD3 experiment, the DDPG comparison on Hopper and the fixed-rule
controls are the evidence for this study. The earlier exploration has its own [instructions](EXPLORATORY.md).
In particular, the Hopper program at the repository root belongs to that earlier work. The TD3 and DDPG
benchmark used here lives in [replication/hopper](replication/hopper).

## Verify without training

Use Python 3.11. The recorded environment uses macOS on Apple silicon. The exact direct dependencies are in
[requirements.txt](requirements.txt). For a separate, clean environment, the setup commands are

```sh
conda create -n rl-cw python=3.11
conda activate rl-cw
python -m pip install -r requirements.txt
```

In an existing environment just activate it. Run the following from the repository root.

```sh
python reproduce.py
python -m pytest -q --ignore=work --deselect=test_pipeline.py::test_study \
  --deselect=test_sign.py::test_complete_study --deselect=test_follow.py::test_follow_study
```

The first command verifies the [input hashes](replication/inputs.sha256), then checks the 60 fresh
training logs, 62 direction evaluations, 162 subsequent evaluations, 60 replay records and 62 recovery and controller records against their configurations. It writes to `work/rebuilt/`. It recalculates
the point estimates, uncertainty intervals,
four main tables, six main figures and the supporting analyses. It compares all 59 output files byte for byte with the
[reference outputs](replication/outputs). There is no network, training, model download or external dataset in
this step. Allow a few minutes. The second command skips the three integration tests that train small policies.
Running the entire test suite includes those training steps. Floating point libraries can produce small last-digit differences on other
systems. The exact comparison will flag these too. Inspect `estimates.csv` for unrounded values, and
`values.json` for the quantities used in the text. Do not use Python's optimisation flag, which disables assertions.

The six figures and four tables use the same TeX fragments as the report. The plots use editable TikZ. To view the figures and tables together, use XeLaTeX with Times New
Roman, fontspec, geometry, booktabs, xcolor and TikZ. LaTeX is optional for checking numbers.

```sh
cd replication/outputs
xelatex figures.tex
cd ../..
```

Tectonic can also compile `figures.tex`. The supplement includes reading notes for the direction cohort and frozen evaluations.

| Item | Regenerated file and records |
| --- | --- |
| Figure 1 | [Views](replication/outputs/views.tex) on the first logged fresh layout, reconstructed by `preview_report.py` using `slalom.course` |
| Table 1 and Figure 2 | [Settings](replication/outputs/table1.tex), [Hopper](replication/outputs/hopper.tex) and logs under `replication/hopper/` and `replication/ski/` |
| Initial comparison | [Estimates](replication/outputs/estimates.csv) for the original pairs, [spacing](replication/outputs/table3.tex) and [brakes](replication/outputs/table4.tex) |
| Table 2 | [Two brake targets](replication/outputs/targets.tex) for 60 fresh agents, [all brake conditions](replication/outputs/completion.tex), [within-view changes](replication/outputs/sensitivity.json) and [changes in contrasts](replication/outputs/fixed_contrasts.csv) |
| Figures 3 and 4 | [Full minus direction](replication/outputs/primary_pairs.tex), [direction minus current](replication/outputs/direction.tex) and [influence of each seed](replication/outputs/direction_seeds.csv) |
| Figure 5 | [First misses](replication/outputs/first_misses.tex), [exit velocities](replication/outputs/reach_estimates.csv) and [gate counts](replication/outputs/gate_checks.json) |
| Figure 6 and Table 3 | [Paired approaches](replication/outputs/twins.tex), [two-gate outcomes](replication/outputs/recovery.tex) and [contrasts](replication/outputs/recovery.json) |
| Table 4 | [Cue reliability at 16 m/s](replication/outputs/cue_test.tex), [completion intervals](replication/outputs/cue_curve.csv) and [paired differences](replication/outputs/fixed_contrasts.csv) |
| Practical benchmark | [Steering benchmark](replication/outputs/benchmark.tex), [validation grid](replication/outputs/grid.csv) and [individual agents](replication/outputs/recovery.json) |
| Supporting checks | [Cue replacement](replication/outputs/table10.tex), [incorrect cues](replication/outputs/table8.tex), [critic estimates](replication/outputs/table11.tex) and [training resets](replication/outputs/resets.csv) |

The first three pages of [the exhibit guide](replication/outputs/figures.tex) follow the paper.
The next page gives all brake conditions and the steering benchmark. The chosen rule had access to
the lateral offset and was tuned on separate rhythm courses. It is a practical reference.

**Which comparison answers which question?** Table 2 changes the view before training on seeds
200–219, then tests all three groups on layouts 750000–750399. The primary estimate includes all
training failures. Table 4 reuses the saved policies on layouts 760000–760239. Use the rows
`gain_16_100` and `gain_16_90` in the paired differences file to compare each cue with the
current-gate group on those 240 courses. Use `loss_16_90` to compare perfect and unreliable
cues within the same direction agents. Each probability applies per turn. The six tested
probabilities are in Table S2. The `layouts` column of the `scheduled_16_0` row counts courses
with nine correct cues in the 90% condition, including scheduled turns a skier never reached.

For the geometry check on those same 240 courses, use `decoy_lateral_base_16`,
`decoy_gap_base_16` and `decoy_width_base_16`. These compare true and substituted inputs
in the same full-preview policies. They measure reliance on individual features after training.
The intervals are pointwise. No additional policy was fitted or selected for these checks.

The remaining pages contain supporting checks. The critic comparison is supplementary. It measures
agreement and prediction errors at entry with learned brakes. It cannot identify why a particular
agent failed to learn. Numerical integration checks use `validation_seed0.csv`.

The [seed breakdown](replication/outputs/direction_seeds.csv) reports raw counts out of 400 and
percentage-point differences for each pair. The `without` columns recalculate the overall mean after
omitting just that row. This is a retrospective sensitivity check. All main estimates include every
training triple. For the seed 202 example, filter [the episode log](results/raw/sign_eval_Pbit_seed202.csv)
to pace 12. Count `finish` and inspect the smallest number of `gates` cleared. Compare pace 0
for the same skier with its own brake. The 12 to 16 m/s change in direction minus current was calculated after inspecting
the two settings. The original prediction concerned full minus direction at 16 m/s.

Each evidence folder pairs `configs/<name>.json` with `results/raw/<name>.csv`. The JSON records retain
the original run paths and software versions. Run times sum worker wall times and overlap during concurrent jobs.
Archived model checksums identify the policies. Checkpoints are excluded. The saved episode rows suffice for all
reported comparisons. Training from scratch is required to obtain new weights.

## Fresh direction experiment

The separate [design](sign_design.json) records the prediction and analysis before training. The 20 new seed
triples use seeds 200–219, standard training layouts and 1,024,000 decisions per actor. P1 sees only the current
gate. Pbit adds the sign of the next lateral displacement. P2 adds its two displacement components and width.
Unused inputs are zero. The same 18 slots go to actor and critics. No checkpoint is selected by performance.

After all 60 models pass the integrity checks, each runs on every unfiltered rhythm layout 750000–750399
with its learned brake and with feedback targets of 12 and 16 m/s. Both hand rules run at both targets.
The primary comparison is P2 minus Pbit completion at 16 m/s. A two-sided 95% interval spanning zero is
inconclusive. Each of 10,000 bootstrap draws resamples paired triples and matched layout indices independently.
The change in P2 minus P1 from the slower to the faster target was a prespecified secondary comparison.

```sh
python sign_queue.py status
python sign_report.py
```

The report command requires the complete fresh cohort and refuses missing records. The initial tag
`slalom-v1` covered the earlier comparisons. The tag `slalom-v2` added the fresh runs and primary analysis.
The tag `slalom-v3` added the combined reproducibility check. Use `slalom-v4` for the frozen-policy extension.
The v5.1 release added first-turn replay. The v6 release added the recovery and steering tests.
Version 7 adds the observation diagram, paired table and seed analysis from the same records.
The report rebuilds `tables/sign_primary.md`, `sign_pairs.md`, `sign_scores.md`, `sign_seeds.md` and LaTeX copies
as well as `sign_values.json` and `sign_by_seed.csv`. The primary output uses percentage points. Speed averages
downhill velocity at decision times within a start, then weights starts equally. Loss counts failures as 60 seconds
or, in the sensitivity analysis, 30 seconds.

### Reading the direction results

The 95% interval for P2 minus Pbit at the 16 m/s target spans zero. The primary evidence is
[the paired comparison](tables/sign_primary.md) and [every triple](tables/sign_seeds.md). The interval
leaves the comparison unresolved. Pbit minus P1 and the change in P2 minus P1 across targets are secondary.

The following checks were added **after** observing the new results. They retain every triple.
The reproduction command writes these files under `work/rebuilt/`.

* `outcomes.csv` counts finishes, misses, boundary stops and deadlines by actor and brake condition.
  The no-gate count overlaps those outcomes. The brake column averages the applied fraction within
  each descent, then across layouts. Pace zero denotes the actor's own brake.
* `resets.csv` differences consecutive P2 reset counts. These measure exposure within each block of
  51,200 decisions. They cannot establish when a policy learnt to finish. Figure S3 highlights the four
  near-zero actors and two slow starts for contrast. The colour choices are retrospective.
* `sensitivity.json` includes the median paired difference, win/tie/loss counts and the range of
  leave-one-triple-out means at 16 m/s. The latter measures sensitivity to individual seeds.
  It also gives within-view changes from 12 to 16 m/s, the achieved Pbit minus P1 speed difference
  at 16 m/s, and the Pbit completion difference against the preview rule at that target. The loss
  comparisons use TD3 at 16 m/s minus the preview rule at 12 m/s on matched layouts. Negative loss
  differences favour TD3. The loss and loss30 suffixes denote 60 and 30 seconds per failure.

## Testing saved policies

The [follow-up](frozen_design.json) is exploratory. The questions were chosen after seeing the direction
study. The design and evaluation code were committed in `4e51aca` before the new runs. No new training,
model selection or exclusions enter these tests. The 342,720 descents used 560.95 worker-seconds in total.
All 60 actors share the same 240 rhythm layouts (760000–760239). Each comparison links to the original
model checksum. There are four sets of `fixed_*` records.

| Experiment | Intervention | Descents |
| --- | --- | ---: |
| `noise` | Vary the probability of a correct turn sign for Pbit at targets 12 and 16 m/s. The perfect reference is the base case in `shape`. | 48,000 |
| `shape` | All three views and both rules. Hold the first gate and signs fixed. Vary the spread of lateral magnitude, gap within class or half-width individually about the generator midpoint. | 208,320 |
| `decoy` | Give P2 one false preview component from a donor course (780000–780239), retaining the true side. Current gate, physical course and feedback brake stay unchanged. | 57,600 |
| `value` | Native commands on rhythm and on standard courses 770000–770239. Both online critics see the actual initial action. Discount the ensuing rewards by 0.99 per decision. | 28,800 |

`python frozen_report.py` regenerates the new results under `work/rebuilt/` without loading weights.
The [reference files](replication/outputs) have the same names. `fixed_seeds.csv` gives every actor or
rule mean and the terminal counts. `fixed_means.csv` averages seeds equally. Target zero means learned
braking. Speed is in m/s, brake is a fraction, completion and saturation are percentages. Saturation is the
share of decisions with absolute command at least 0.99, averaged across starts. `error` is first online
critic minus realised discounted return, `error2` uses the second. MAE averages absolute errors.
`fixed_totals.json` counts the runs and starts. `fixed_contrasts.csv` contains the following paired estimates.

* `pace` uses the original 400 layouts, taking the named completion difference at 16 minus that at 12.
  P2 versus P1 was a specified secondary comparison. Decomposing that change came later.
* `gain` subtracts P1 from Pbit. `loss` here measures the drop in completion from a perfect sign,
  in percentage points. `loss_change` compares the 90% drop at 16 with the drop at 12.
  Each of the nine turns has a common uniform draw, held fixed through the approach. The crossed
  bootstrap samples layouts with their error patterns. `scheduled` is a further exploratory split by
  the number of incorrect cues assigned at 90%, counting turns even if the actor fails earlier.
* `spread` takes the P2 minus Pbit gap at high spread less the gap at low spread. `high` gives the
  high-spread gap itself. Lateral steps and gaps accumulate from the preceding altered gate.
  `decoy` subtracts P2 with a replacement from P2 with truthful preview on the same physical course.
  `truth_change` takes this contrast at high spread less the same contrast at base spread.
* `q1` measures average signed prediction error in reward units. Its sign counts describe errors,
  not policy wins. Means in the other rows are in percentage points. The intervals are pointwise,
  with the same resampling scheme as in the direction study. A fixed rule has no training replicates.

The entry check measures one realised trajectory per start. Partial observations hide future turns.
Error includes this variability and any change of course distribution. The final networks cannot
establish when a training failure arose. Cue replacement tests use of an input after training.
They do not estimate the effect of deleting it during training.

## First-turn prediction and example trajectories

The [replay design](reach_design.json) was recorded after the direction and cue results and before recovering
states. This is exploratory. For each of the 60 saved policies, `reach.py` reconstructed the complete evaluation
CSV in memory and required the original SHA-256 digest before writing an exit record. All 72,000 earlier
descents matched exactly. Replays took 101.841 worker-seconds. These are repeated measurements on the
existing sample. They add no independent runs. The extra columns measure the first control decision after
passing the first gate, including the fractional brake command for that decision. An empty exit file is correct
for an actor that never reached the opening. The complete start and terminal records remain in `sign_eval_*`.

`python reach_report.py` uses the original logged outcomes and the replayed exits to regenerate the warning
test, physical diagram and trajectories. Run `python reproduce.py` first so that the cue and geometry estimates
are present too. No checkpoint is required for analysis.

For remaining vertical gap L, downhill speed v, lateral speed u and next centre c with half-width w, set
T = L/v. At the observed speed and braking, A is the lower of the acceleration limits implied by the minimum
radius and residual grip. The margin is w + A T²/2 − |c − x − uT|. Negative margins flag risk at the second
gate. `stationary` drops only the uT displacement, leaving speed and acceleration unchanged. This approximation
ignores changes in velocity, heading, braking and the finite control interval. It is not a physical guarantee.

* `reach_counts.csv` lists first passages, flags, true and false positives and true and false negatives. Failure
  means the skier passed exactly one gate. Starts that never passed gate one are outside this conditional test.
* `reach_estimates.csv` gives failure percentages with and without a flag, their difference, and the percentage
  of all failures caught. The paired Pbit minus P1 rows give changes in signed lateral velocity (m/s towards
  the next gate), warning rates and second-gate failures (percentage points). The view suffixes give levels.
  The crossed bootstrap recomputes each ratio. Undefined draws are excluded and the number retained is given.
  With three P1 flags at target 12, the conditional risk is too sparsely supported to interpret.
* `reach_seeds.csv` and `reach_totals.json` give individual actors and run counts. `example.csv` identifies
  the first flagged P1 failure at 16 with a paired Pbit pass, in seed and layout order. The trajectory panel
  shows the first successful P2 seed and two previously identified failures on course 750000. Both examples
  illustrate how the comparisons work. Frequencies use all eligible starts.
* File names from earlier releases remain stable. The exhibit guide starts with the paper figures and tables.
  The physical approximation and critic analysis are supplementary.

## Recovery distance and the steering rule

The [evaluation design](recovery_design.json) was fixed after examining first misses and incorrect cues,
before running either new evaluation. The original geometry hypothesis remains primary for training.
All 20 Pbit and P1 policies are reused. The full courses have ten gates even when scoring only the first two.

* `gate_report.py` describes the older runs retrospectively. Gate counts use all starts as their
  denominator. The single-error subset uses scheduled errors including those never reached. A lost
  finish is a matched finish with the true sign and a failure with the false one. The script resamples
  the ratio of losses at the misreported gate to all lost finishes within each bootstrap draw.
* The recovery test uses layouts 830000–830399. The first direction alone is reversed. Moving
  gates 2–10 by 7 m preserves the entire first approach for each cue. The primary endpoint is the
  difference in true-minus-reversed pass rates between the short and long versions at 16 m/s.
  `recovery_report.py` verifies first-exit states, negative controls and all paired outcomes.
  For the short gap, true minus P1 and P1 minus reversed are descriptive contrasts between different
  trained policies. The 38.34 point recovery estimate compares cues and gaps within a policy.
* The grid has 96 triples of aim offset, position gain and exit-velocity gain. The rule requests
  lateral acceleration `kp * e / t^2 - kv * (w - u) / t` with projected aim error `e`, estimated time
  `t` (at least 0.35 s), desired exit velocity `w` and current lateral velocity `u`. The brake is fixed.
  Selection on 840000–840159 maximises finishes, then minimises loss at 60 seconds, then uses grid
  order. The selected triple (0.2, 5, 0) keeps the aim offset. Its 98.25% completion on 850000–850399
  exceeds the original rule's 30.25% and Pbit's 90.76%. The intervals condition on this choice.
* `recovery_seeds.csv`, `recovery.json`, `grid.csv` and `gate_checks.json` give per-seed effects,
  aggregate contrasts and individual benchmark scores, validation results and retrospective checks. The fixed rule is evaluated
  once per course. Paired comparisons with a policy resample courses and training seeds independently.
  The paired test used 51.81 worker-seconds and the grid and benchmark 22.95 on the same laptop.
  The selected rule uses lateral magnitude and validation on rhythm courses. The learned policy sees
  only direction beyond the current gate and trained on standard courses. The ranking is conditional
  on this deployment setting.

## Full reruns

Use a fresh checkout. Run one stage at a time. The commands below isolate new work under `work/retrain/`
so the stored evidence stays intact. The prepare step is quick. The training stages take hours.

```sh
python retrain.py prepare
python retrain.py hopper
python retrain.py slalom
python retrain.py summarise
python retrain.py direction
python retrain.py frozen
python retrain.py reach
python retrain.py recovery
```

* Hopper uses TD3 and DDPG, seeds 0–4, 300,000 steps per run, deterministic tests every 5,000 steps on
  starts 3000–3009, plus a random baseline. The endpoint is the last checkpoint. The original implementation
  used a shared environment wrapper module. The stand-alone launcher retains its Hopper settings and removes
  the unused second task and that task's dependencies.
* Slalom trains P1 and P2 for each seed 30–39, certifies the original banks, runs the rules, scores the frozen actors
  and repeats the two later interventions. The original bank begins at 100000, rhythm at 200000, probes at
  300000, the spacing test at 730000 and the held-out pace study at 740000. The final test schedule is recovered
  from its logged configuration. The summarise command writes the new estimates and drawings under
  `work/retrain/work/rebuilt/`. New wall times and potentially new model hashes are expected.
* On an M4 MacBook Air with 16 GiB, the original jobs took 1.74 worker-hours for Hopper and 6.01 for TD3
  ski training. The original evaluations and validation took 145.4 worker-seconds in total, including
  39.9 for spacing and 45.0 for the brake comparison. Each run uses one CPU thread.
  The direction cohort uses three workers, one per view, and three times the earlier ski training budget.
  The 60 fresh actors required 22.49 worker-hours and the 62 evaluations took 183.35 worker-seconds.
  With the later tests and replays, the recorded slalom evaluations total about 18 worker-minutes
  (145.4 + 183.35 + 560.95 + 101.841 + 51.81 + 22.95 seconds). Allow an overnight run for training.
  Concurrent worker times overlap.

Use `python retrain.py direction` for fresh training from the release. Then `python retrain.py frozen`
scores those new weights in the isolated folder, taking several minutes on the reference laptop. It also
regenerates the post-study outputs there. The `reach` step replays the direction evaluations from that same directory and rebuilds the first-turn analysis. The recovery step uses the same fixed actors and searches only the hand controller grid. The preparation step refuses to replace different source files
left by an older release. Start in a clean extraction of this release if that check fails.
A separate working directory
with an interrupted root queue and its models can resume with `python sign_queue.py run`.
On macOS, `python background.py sign_queue` starts the same
queue as a one-off user job with idle-sleep prevention. Choose one launch route. Keep the lid open and the
charger attached. Check `Status.command`, `work/sign_queue.log` and `work/sign_queue.err`. Below 30% on
battery the launcher waits between jobs. Below 2 GiB free it stops. Completed runs are verified before reuse.
An interrupted run restarts from its seed under a new attempt name. Do not start a second study in parallel.

## Interpretation and limitations

The task, gate generator, observation masks, controls and experimental interventions are the project contribution.
The learning updates come from Stable-Baselines3. The first TD3 comparison was a planned secondary check
within a broader study. The paired spacing and braking tests followed inspection of the original results.
The 400-course pace check reused actors. Only the direction study adds fresh training seeds. The simulator
has exact coordinates, planar motion and no body mechanics. A shared feedback law does not guarantee identical
speeds. Completion can saturate at the slower target. These tests cannot establish how real skiers use gaze.

## Sources and attribution

* S. Fujimoto, H. van Hoof and D. Meger, [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html), ICML 2018, Section 6.1 and Figure 5(b). This is a reduced-scale comparison on Hopper-v5, with a different environment version and implementation, five seeds and a shorter budget.
* T. P. Lillicrap et al., [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971), ICLR 2016.
* A. Raffin et al., [Stable-Baselines3](https://www.jmlr.org/papers/v22/20-1364.html), JMLR 2021. The [v2.9.2 implementation](https://github.com/DLR-RM/stable-baselines3/releases/tag/v2.9.2) is MIT licensed. Gymnasium 1.2.3 uses the MIT licence and MuJoCo 3.17.0 uses Apache 2.0. These packages are dependencies and are not redistributed.
* Imperial College London, BIOE70077 Lecture 8 and Lab 8, 2026–27. The run records, bootstrap utilities, plotting conventions and table routines adapt the lab material. The teaching materials remain subject to the university's terms.

## Acknowledgements

I used [OpenAI Codex](https://openai.com/codex/) with GPT-6 (CLI 0.177.4 and 0.178.0-alpha.5 for slalom and desktop 26.519.81530
for the earlier benchmark) for planning, code, tests, experiment execution, analysis, figures, drafting, review
and reproducibility checks. OpenAI Codex scheduling triggered the overnight review. Codex also helped
derive and test the first-turn approximation and check the release. OpenAI's built-in search, browser
and PDF tools supported source, course guidance and document checks.
[Anthropic Claude Opus 5.5](https://claude.ai/) assisted earlier project planning. Numerical results come
from the logged simulations.

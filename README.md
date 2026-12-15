# Is one bit enough? Gate preview and speed in TD3 slalom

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
python -m pytest -q --deselect=test_pipeline.py::test_study \
  --deselect=test_sign.py::test_complete_study --deselect=test_follow.py::test_follow_study
```

The first command verifies the [input hashes](replication/inputs.sha256), then checks the 60 fresh
training logs, 62 direction evaluations and 162 subsequent evaluation files against their configurations. It writes to `work/rebuilt/`. It recalculates
the point estimates, uncertainty intervals,
eleven tables and nine vector figures. It compares all 31 output files byte for byte with the
[reference outputs](replication/outputs). There is no network, training, model download or external dataset in
this step. Allow a few minutes. The second command skips the three integration tests that train small policies.
Running the entire test suite includes those training steps. Floating point libraries can produce small last-digit differences on other
systems. The exact comparison will flag these too. Inspect `estimates.csv` for unrounded values, and
`values.json` for the quantities used in the text. Do not use Python's optimisation flag, which disables assertions.

The figures are editable TikZ. To view the figures and tables together, use XeLaTeX with Times New
Roman, fontspec, geometry, booktabs, xcolor and TikZ. LaTeX is optional for checking numbers.

```sh
cd replication/outputs
xelatex figures.tex
cd ../..
```

Tectonic can also compile `figures.tex`. The five-page output includes reading notes for the direction cohort and frozen evaluations.

| Item | Run records and calculation |
| --- | --- |
| Table 1 | Logged settings across the two Hopper methods and both original ski views |
| Figure 1 | First rhythm layout, seed 30 trajectories in `replication/ski/results/raw/cross_*_traces.csv` |
| Figure 2 | Five paired returns in `replication/hopper/results/raw/`, 60 evaluations per seed |
| Figure 3 and Table 2 | Original TD3 seeds 30–39 and fixed reference records in `replication/ski/` |
| Table 3 | Matched layouts in `replication/diagnostic/` with and without six longer gaps |
| Figures 4–5 and Table 4 | New layouts in `replication/holdout/`, same frozen policies and common brake law |
| Figure 6 and Tables 5–7 | Fresh study records in the root results and configs folders, checked by `sign_checks.py` |
| Figure 7 and Table 8 | Change with target on the original 400 layouts and reliability sweep on 240 additional layouts |
| Tables 9–10 | Matched changes in physical spread and individual preview cues on those 240 layouts |
| Figure 8 and Table 11 | Online critic estimates at entry, realised returns and action limits on 240 layouts per bank |
| Figure 9 | First paired approach to the three recorded continuations, seed 30 |
| Numerical checks | `validation_seed0.csv`, reference integration at 10 and 5 ms |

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
Exploratory contrasts include the change in P2 minus P1 from the slower to the faster target.

```sh
python sign_queue.py status
python sign_report.py
```

The report command requires the complete fresh cohort and refuses missing records. The initial tag
`slalom-v1` covered the earlier comparisons. The tag `slalom-v2` added the fresh runs and primary analysis.
The tag `slalom-v3` added the combined reproducibility check. Use `slalom-v4` for the frozen-policy extension.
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
  51,200 decisions. They cannot establish when a policy learnt to finish. Figure 6 highlights the four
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
  ski training. Evaluation and reference validation took 145.4 worker-seconds. Each run uses one CPU thread.
  The direction cohort uses three workers, one per view, and three times the earlier ski training budget.
  The 60 fresh actors required 22.49 worker-hours and the 62 evaluations took 183.35 worker-seconds.
  Allow an overnight run. Concurrent worker times overlap.

Use `python retrain.py direction` for fresh training from the release. Then `python retrain.py frozen`
scores those new weights in the isolated folder, taking several minutes on the reference laptop. It also
regenerates the post-study outputs there. The preparation step refuses to replace different source files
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

I used [OpenAI Codex](https://openai.com/codex/) with GPT-6 (CLI 0.177.4 for slalom and desktop 26.519.81530
for the earlier benchmark) for planning, code, tests, experiment execution, analysis, figures, drafting, review
and reproducibility checks. OpenAI Codex scheduling triggered the overnight review. OpenAI's built-in search and
PDF tools supported source and document checks.
[Anthropic Claude Opus 5.5](https://claude.ai/) assisted earlier project planning. Numerical results come
from the logged simulations.

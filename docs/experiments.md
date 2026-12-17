# Experiments and interpretation

[Back to the study](../README.md) · [Results by figure](results.md) · [Running the code](running.md)

The paper uses the original ten training pairs for motivation and the new twenty triples for the main study.
Follow-ups use those same trained policies. Each section below links to the design for that stage.
Individual program commands on this page refer to the [prepared study directory](running.md#inspect-individual-programs).
For all the reported results, run `python reproduce.py` from the release root.

## Fresh direction experiment

The separate [design](../experiments/direction/sign_design.json) records the prediction and analysis before training. The 20 new seed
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
Version 7 added the observation diagram, paired table and seed analysis from the same records.
Version 8 separated the target and reliability comparisons. Version 9 reorganises the source and retains the same results.
The report rebuilds `tables/sign_primary.md`, `sign_pairs.md`, `sign_scores.md`, `sign_seeds.md` and LaTeX copies
as well as `sign_values.json` and `sign_by_seed.csv`. The primary output uses percentage points. Speed averages
downhill velocity at decision times within a start, then weights starts equally. Loss counts failures as 60 seconds
or, in the sensitivity analysis, 30 seconds.

### Reading the direction results

The 95% interval for P2 minus Pbit at the 16 m/s target spans zero. The primary evidence is
[the paired comparison](../tables/sign_primary.md) and [every triple](../tables/sign_seeds.md). The interval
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

The [follow-up](../experiments/reliability/frozen_design.json) is exploratory. The questions were chosen after seeing the direction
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
The [reference files](../replication/outputs) have the same names. `fixed_seeds.csv` gives every actor or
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

The [replay design](../experiments/exit/reach_design.json) was recorded after the direction and cue results and before recovering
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

The [evaluation design](../experiments/recovery/recovery_design.json) was fixed after examining first misses and incorrect cues,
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

## Interpretation and limitations

The task, gate generator, observation masks, controls and experimental interventions are the project contribution.
The learning updates come from Stable-Baselines3. The first TD3 comparison was a planned secondary check
within a broader study. The paired spacing and braking tests followed inspection of the original results.
The 400-course pace check reused actors. Only the direction study adds fresh training seeds. The simulator
has exact coordinates, planar motion and no body mechanics. A shared feedback law does not guarantee identical
speeds. Completion can saturate at the slower target. These tests cannot establish how real skiers use gaze.

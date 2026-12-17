# Find a result

[Back to the study](../README.md) · [Experiments and interpretation](experiments.md) · [Running the code](running.md)

Open the linked files to inspect the published values. The same filenames appear in `work/rebuilt/` after reproduction.
Use the names in this index to match the paper. Some numbered filenames predate the final table order.

| Item | Regenerated file and records |
| --- | --- |
| Figure 1 | [Views](../replication/outputs/views.tex) on the first logged fresh layout, reconstructed by `preview_report.py` using `slalom.course` |
| Table 1 and Figure 2 | [Settings](../replication/outputs/table1.tex), [Hopper](../replication/outputs/hopper.tex) and logs under `replication/hopper/` and `replication/ski/` |
| Initial comparison | [Estimates](../replication/outputs/estimates.csv) for the original pairs, [spacing](../replication/outputs/table3.tex) and [brakes](../replication/outputs/table4.tex) |
| Table 2 | [Two brake targets](../replication/outputs/targets.tex) for 60 fresh agents, [all brake conditions](../replication/outputs/completion.tex), [within-view changes](../replication/outputs/sensitivity.json) and [changes in contrasts](../replication/outputs/fixed_contrasts.csv) |
| Figures 3 and 4 | [Full minus direction](../replication/outputs/primary_pairs.tex), [direction minus current](../replication/outputs/direction.tex) and [influence of each seed](../replication/outputs/direction_seeds.csv) |
| Figure 5 | [First misses](../replication/outputs/first_misses.tex), [exit velocities](../replication/outputs/reach_estimates.csv) and [gate counts](../replication/outputs/gate_checks.json) |
| Figure 6 and Table 3 | [Paired approaches](../replication/outputs/twins.tex), [two-gate outcomes](../replication/outputs/recovery.tex) and [contrasts](../replication/outputs/recovery.json) |
| Table 4 | [Cue reliability at 16 m/s](../replication/outputs/cue_test.tex), [completion intervals](../replication/outputs/cue_curve.csv) and [paired differences](../replication/outputs/fixed_contrasts.csv) |
| Practical benchmark | [Steering benchmark](../replication/outputs/benchmark.tex), [validation grid](../replication/outputs/grid.csv) and [individual agents](../replication/outputs/recovery.json) |
| Supporting checks | [Cue replacement](../replication/outputs/table10.tex), [incorrect cues](../replication/outputs/table8.tex), [critic estimates](../replication/outputs/table11.tex) and [training resets](../replication/outputs/resets.csv) |

The first three pages of [the exhibit guide](../replication/outputs/figures.tex) follow the paper.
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

The [seed breakdown](../replication/outputs/direction_seeds.csv) reports raw counts out of 400 and
percentage-point differences for each pair. The `without` columns recalculate the overall mean after
omitting just that row. This is a retrospective sensitivity check. All main estimates include every
training triple. For the seed 202 example, filter [the episode log](../results/raw/sign_eval_Pbit_seed202.csv)
to pace 12. Count `finish` and inspect the smallest number of `gates` cleared. Compare pace 0
for the same skier with its own brake. The 12 to 16 m/s change in direction minus current was calculated after inspecting
the two settings. The original prediction concerned full minus direction at 16 m/s.

Each evidence folder pairs `configs/<name>.json` with `results/raw/<name>.csv`. The JSON records retain
the original run paths and software versions. Run times sum worker wall times and overlap during concurrent jobs.
Archived model checksums identify the policies. Checkpoints are excluded. The saved episode rows suffice for all
reported comparisons. Training from scratch is required to obtain new weights.

## Which program produced it?

| Paper item | Program | What to look for |
| --- | --- | --- |
| Figure 1 | [Views](../analysis/preview_report.py) | Three views of one course |
| Table 1 and Figure 2 | [Settings](../analysis/rebuild.py), [estimates](../replication/estimates.py), [curves](../replication/charts.py) | Hopper training settings and score curves |
| Table 2 and Figure 4 | [Target comparison](../analysis/preview_report.py) | Paired completion and changes across targets |
| Figures 3 and 5 | [Gate analysis](../analysis/gate_report.py) | Individual training pairs and first misses |
| Section 5.4 | [Exit analysis](../analysis/reach_report.py) | Velocity towards gate two |
| Figure 6 and Table 3 | [Paths](../analysis/gate_report.py), [recovery](../analysis/recovery_report.py) | Same first turn, two gaps |
| Table 4 | [Cue table](../analysis/preview_report.py), [paired contrasts](../analysis/frozen_report.py) | Per-turn reliability |
| Sections 5.7 and 5.8 | [Substitution](../analysis/frozen_report.py), [steering rule](../analysis/recovery_report.py) | Distance, gap, width and benchmark |

## Check one claim by hand

Open [the paired counts](../replication/outputs/direction_seeds.csv). Sum `current_finishes_16` and
`direction_finishes_16` separately. The totals are 4,924 and 7,303. Divide each by 8,000 starts to obtain
61.55% and 91.29%. The difference is 29.74 percentage points. For uncertainty, the unit of training
replication is the seed. [The analysis](../analysis/shared/report.py) resamples the 20 matched triples
and 400 layouts separately, keeping all views together.

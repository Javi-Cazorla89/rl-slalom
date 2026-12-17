# Running the study

[Back to the study](../README.md) · [Results by figure](results.md) · [Experiments and interpretation](experiments.md)

## Rebuild from the recorded runs

Use Python 3.11. The recorded environment uses macOS on Apple silicon. The exact direct dependencies are in
[requirements.txt](../requirements.txt). For a separate, clean environment, the setup commands are

```sh
conda create -n rl-cw python=3.11
conda activate rl-cw
python -m pip install -r requirements.txt
```

If that environment already exists, activate it with `conda activate rl-cw`. From the extracted release root run

```sh
python reproduce.py
python -m pytest -q
```

The first command verifies the [1,095 input hashes](../replication/inputs.sha256), then checks the 60 fresh
training logs, 62 direction evaluations, 162 subsequent evaluations, 60 replay records and 62 recovery and controller records against their configurations. It writes to `work/rebuilt/`. It recalculates
the estimates, uncertainty intervals, four main tables, six main figures and supporting analyses.
It compares all 59 [reference outputs](../replication/outputs) and ten [score files](../tables) byte for byte. There is no network, training, model download or external dataset in
this step. Allow a few minutes. The default test selection excludes three tests that fit policies. Only opt in to those tests with `python -m pytest -q -m training` if you intend to train. Floating point libraries can produce small last-digit differences on other
systems. The exact comparison will flag these too. Inspect `estimates.csv` for unrounded values, and
`values.json` for the quantities used in the text. Do not use Python's optimisation flag, which disables assertions.

## Why the working copy exists

The original run configurations include hashes of programs and refer to their original filenames.
[The launcher](../reproduce.py) copies the grouped sources and recorded inputs to a temporary directory.
[The original analysis](../analysis/rebuild.py) checks the manifest there and recomputes the outputs.
Only after all comparisons pass does the launcher copy the results to `work/rebuilt/`.
No earlier build supplies missing results. An intermediate `charts.npz` holds plot data and
`figures.tex` is the supplied typesetting template. Neither is one of the 59 generated reference files.

## View the figures together

The six figures and four tables use the same TeX fragments as the report. The plots use editable TikZ.
XeLaTeX with Times New Roman, fontspec, geometry, booktabs, xcolor and TikZ can compile the guide.
LaTeX is optional for checking numbers.

```sh
cd work/rebuilt
xelatex figures.tex
cd ../..
```

Tectonic can also compile `figures.tex`.

## Inspect individual programs

For a lasting copy of the original working layout, run the following from the release root once.

```sh
python reproduce.py prepare
cd work/study
```

Preparation places the original programs, designs and selected records in `work/study/`.
It does not train agents or replace an existing directory. Use a fresh extraction for a second copy.
The [methods guide](experiments.md) uses filenames relative to this directory.
To verify the input list independently from here, run `shasum -a 256 -c replication/inputs.sha256`.
The original exploratory tools are available here too. They require their own runs for the viewer and queues.

## Optional training from scratch

The following commands **train new agents**. The checks above are independent of these commands.

Start inside the prepared directory. Run one stage at a time. The commands below isolate new work under `work/retrain/`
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

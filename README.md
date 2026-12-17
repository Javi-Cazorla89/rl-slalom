# Looking ahead in simulated slalom with TD3

A skier can clear one gate while drifting away from the next. How much does it help to
know which side the next gate is on? Does knowing its exact position and width help further?

[Results by figure and table](docs/results.md) · [Experimental design](docs/experiments.md) · [Reproduction guide](docs/running.md)

## Main result

Twenty matched sets of three TD3 agents each faced the same 400 unseen courses.
A finish means clearing all ten gates. The automatic brake targets downhill speed while TD3 steers.

| What the skier sees | 12 m/s target | 16 m/s target |
| --- | ---: | ---: |
| Current gate (P1) | 96.71% | 61.55% |
| Current gate and the side of the next one (Pbit) | 92.70% | 91.29% |
| Both gates in full (P2) | 78.03% | 76.47% |

At 16 m/s, [adding direction](tables/sign_pairs.md) gained 29.74 percentage points
(95% interval 20.71 to 37.74). The [primary comparison](tables/sign_primary.md)
of full preview with direction alone was inconclusive at −14.81 points (−35.12 to 3.59).
[Individual runs](tables/sign_seeds.md) show how a few large losses affected the mean.

In a [separate experiment](experiments/recovery/recovery_design.json), the same skier received
a correct or reversed first cue. Moving gate two seven metres downhill reduced the penalty for a
wrong cue from 39.56 to 1.23 points at the faster target. This test counted the first two gates only.

## Check the results without training

Use Python 3.11 with the [pinned packages](requirements.txt). From the root of the checkout or extracted ZIP, run

```sh
python reproduce.py
python -m pytest -q
```

The first command verifies the saved runs and compares 59 outputs and ten supporting score files
byte for byte with the published results. Open `work/rebuilt/` after it succeeds. The second runs the tests that require
no training. Neither command needs model weights, a network connection or an external dataset.
See [setup and optional reruns](docs/running.md) for a fresh environment.

## Read the code in order

| Question | Start here |
| --- | --- |
| How does the skier move and what can it see? | [Simulator](simulator/slalom.py) · [Courses](simulator/courses.py) |
| What did the study predict? | [Design recorded before training](experiments/direction/sign_design.json) |
| How did TD3 learn and how were finishes counted? | [Training](experiments/direction/sign_td3.py) · [Evaluation](experiments/direction/sign_eval.py) |
| How were the groups compared? | [Paired analysis](analysis/sign_report.py) · [All brake conditions](tables/sign_scores.md) |
| Did the skier prepare for the next gate? | [Exit velocity](experiments/exit/reach.py) · [First misses](analysis/gate_report.py) |
| What if the cue is wrong? | [Cue errors](experiments/reliability/frozen.py) · [Recovery and steering rule](experiments/recovery/recovery.py) |
| Where is the TD3 and DDPG benchmark? | [Hopper](replication/hopper/hopper.py) · [Scores](replication/outputs/estimates.csv) |

For a worked example, [reconstruct the 29.74-point gain](docs/results.md#check-one-claim-by-hand).
The simulator is a point on a smooth slope. These results concern learned control in this simulator.

## Where the records live

- [Raw runs](results/raw) and [configurations](configs) share a filename stem. The [first studies](replication)
  have separate records for Hopper, the initial ten pairs, spacing and braking.
- [Analysis](analysis) generates the [reference outputs](replication/outputs). The launcher restores the
  original filenames in a temporary directory so the stored checksums remain valid.
- [Earlier exploratory work](exploratory/EXPLORATORY.md) includes the PPO and A2C pilots, their viewer
  and job queues. Those experiments are separate from the TD3 paper.

## Sources and attribution

* S. Fujimoto, H. van Hoof and D. Meger, [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html), ICML 2018, Section 6.1 and Figure 5(b). This is a reduced-scale comparison on Hopper-v5, with a different environment version and implementation, five seeds and a shorter budget.
* T. P. Lillicrap et al., [Continuous control with deep reinforcement learning](https://arxiv.org/abs/1509.02971), ICLR 2016.
* A. Raffin et al., [Stable-Baselines3](https://www.jmlr.org/papers/v22/20-1364.html), JMLR 2021. The [v2.9.2 implementation](https://github.com/DLR-RM/stable-baselines3/releases/tag/v2.9.2) is MIT licensed. Gymnasium 1.2.3 uses the MIT licence and MuJoCo 3.17.0 uses Apache 2.0. These packages are dependencies and are not redistributed.
* Imperial College London, BIOE70077 Lecture 8 and Lab 8, 2026–27. The run records, bootstrap utilities, plotting conventions and table routines adapt the lab material. The teaching materials remain subject to the university's terms.

## Acknowledgements

I used [OpenAI Codex](https://openai.com/codex/) with GPT-6 (CLI 0.177.4 and 0.178.0-alpha.5 for slalom and desktop 26.519.81530
for the earlier benchmark) for planning, code, tests, experiment execution, analysis, figures, drafting, review,
repository organisation and reproducibility checks. OpenAI Codex scheduling triggered the overnight review. Codex also helped
derive and test the first-turn approximation and check the release. OpenAI's built-in search, browser
and PDF tools supported source, course guidance and document checks.
[Anthropic Claude Opus 5.5](https://claude.ai/) assisted earlier project planning. Numerical results come
from the logged simulations.

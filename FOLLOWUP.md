# Follow-up study • 14 December 2026

This design follows inspection of the original PPO study and exploratory pacing checks. It is separate
from PROTOCOL.md. Record the design locally before the new runs, retain its checksum, and report findings
as follow-up evidence. No claim of independent preregistration. TD3 is a separate original-study check.

## Training

Use twenty paired seeds 100–119. Each arm gets 1,024,000 interactions with the original PPO hyperparameters,
reward, slope, grip budget, limits and integrator. Use eight serial environments per process. Keep identical
19-input networks with one reserved grip slot and the original steering action. The last slot is zero when
hidden, otherwise actual grip divided by 13. Outside the grip study, grip is hidden. Policy tests are
deterministic. Use only the final update. All control swaps use feedback from the state actually reached.

| Arm | View | Spacing in training | Second action | Grip |
| --- | --- | --- | --- | --- |
| base1, baseBit, base2 | P1, Pbit, P2 | standard | direct brake | fixed hidden |
| mix1, mixBit, mix2 | P1, Pbit, P2 | mixed training | direct brake | fixed hidden |
| pace1, paceBit, pace2 | P1, Pbit, P2 | mixed training | target speed | fixed hidden |
| fixedSeen | P2 | mixed training | direct brake | fixed shown |
| randBlind, randSeen | P2 | mixed training | direct brake | random hidden, random shown |

Training course seeds are 2,000,000,000 + 1,000,000 × stream + zero-based episode, where stream is
8 × training seed + environment index. Use the standard course generator. Independently of the layout,
mixed training shortens six gaps by 7 m with probability 0.5 per episode. Randomised grip is uniform
from 9.5 to 13 m/s² per episode. Identical external draws by stream and episode, different reset counts
possible. Record episode counts. Map the second clipped action a of a pace policy to 15 + 5a m/s and
use the original brake feedback. The mapping is shared in training and testing. Neither controller can
propel the skier. Preserve direct braking and other physics in all remaining arms.

## Design and outcomes

1. **Spacing.** Primary comparison is mix2 minus base2 completion on fresh rhythm courses. Test P1 and
   Pbit likewise. Check standard and mixed transfer, brake use, gates, steering saturation, speed, time
   on joint finishes, loss on all starts and a common 14 m/s brake swap for both P2 arms.
2. **Pacing.** Compare mix2, pace2, mix2 steering plus a fixed brake (14 m/s and development-selected),
   hand steering plus brake (12 m/s and selected), and a geometry-dependent hand rule. Main contrast
   is pace2 minus mix2 in all-start loss on rhythm, lower is better. Check for indiscriminate slowing.
3. **Information.** Use 200 matched families (720000–720199) for all nine preview arms. Preserve rhythm
   layout x positions, widths and later gaps. Gate one at 20 m. Gate two either 12 or 23 m later, with
   the same turn direction and offset. Cross with entry speeds 14 and 17 m/s. Record braking impulse
   requested over the first 0.9 s (fraction × 6 m/s² integrated over time), heading, speed after the
   action crossing gate one, first two gates and full completion. Even unopposed downhill acceleration
   cannot reach gate one by 0.9 s. P1 and Pbit must issue identical commands up to the crossing across
   each pair. Main contrast is (P2 minus Pbit completion at 12 m gap) minus (P2 minus Pbit at 23 m),
   for direct mixed training at 17 m/s. Check whether early braking changes. Sensitivity alone cannot
   demonstrate a useful cue. No equivalence claim from an interval spanning zero.
4. **Grip.** Cross fixed and random training with hidden and visible grip, using mix2 as fixed hidden.
   Evaluate identical rhythm layouts at grip 8, 9.5, 11.25 and 13 m/s². Grip 8 is extrapolation.
   Primary contrast is random minus fixed training with grip hidden at 9.5. Also estimate the interaction
   with observability. Compare conventional rules with nominal versus true steering grip. A constant
   observed grip during training provides no experience of variation.
5. **Conventional comparison.** Use four candidates per tuned family, identical development layouts
   (710000–710063) and mean 60 s loss equally over rhythm, fast and ice. Pool learned candidates
   over all 20 training seeds. Fixed brake targets 12, 14, 16, 18 m/s for the hand and hybrid families.
   Geometry-aware hand steering uses the original preview rule and a target of clip(18 − k |dx| / dy,
   10, 18) m/s for the next turn, k in 8, 12, 16, 20, and 18 at the last gate. No hidden geometry.
   For optional calibrated direct and pace policies test brake-action offsets of 0, 0.1, 0.2, 0.3
   or target reductions of 0, 1, 2, 3 m/s respectively, clipped to their action ranges. The unchanged
   trained policies are always reported. Break ties in listed order. Tune hand steering at nominal grip,
   then use the same choices for the true-grip checks. Main contrast is selected hybrid minus selected
   geometric rule in rhythm loss. Equal grid counts do not equalise engineering time or training compute.

## Held-out evaluation

Use all 400 consecutive seeds 700000–700399 per bank, with no feasibility selection. Standard and mixed
share x, widths and underlying gap draws. Mixed shortens the six gaps at indices 1, 2, 4, 5, 7 and 8.
Rhythm uses the original rhythm generator. Fast entry (17 m/s), ice (9.5), intermediate (11.25) and
low grip (8) each change one factor on those same rhythm layouts. Nominal entry 14, grip 13.
Freeze all training and development choices before final testing. Each deterministic reference runs
once per course. Only compare policies on matching courses. Completion is the fraction crossing ten gates.
Loss uses finish seconds or 60 for failure, with 30 as sensitivity. Joint time is descriptive.
Use paired percentile intervals over training seeds conditional on courses, and an independent resampling
of paired seeds and paired courses (10,000 draws each, seed 0). A fixed reference contributes no independent
training seeds. Intervals are pointwise, without familywise adjustment. Treat the spacing question as primary
and all other tests as secondary. Keep all attempts. Only restart technical failures, with unchanged settings.

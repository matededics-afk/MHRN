# From an observation to a local update

The self-contained subset uses the December 2026 A12 core unchanged. The labels A0 and A1 below denote settings of the architecture factor inside A12.

1. For G projects and N questions, the A9 adapter supplies a [G,N,348] tensor. The last axis concatenates 80 history features, 16 observation coordinates and seven 36-component operation words (five target and two question). See mhrn/cognicore/a9/events.py and kernel.py.
2. Core.encode combines role, object, target and question. For seed s and projection w it initializes two real states s ± tanh(w) and opposite question-minus-target signals. State and signal both have shape [G,2N,64].
3. A0 uses the wave transform. A1 uses a bank of 16 real 64 by 64 operators. See waves, op and opcore in core.py for the mixing rules. The two configurations have different parameter counts. A difference between arms alone cannot establish equal-capacity superiority.
4. For fixed evidence e, write F(z) for one transition. In anchored mode z0=h, z1=F(h), d=z1-h. Subsequent steps use z ← z + η[z1 + β(F(z)−z−d)−z], with η=β=0.5 by default. This subtracts the initial displacement. A small residual does not certify truth.
5. Core.read returns four joint scores and one utility logit per question. target_only reduces the scores to a binary decision. The host generates candidates. Its cost matters when the domain grows.
6. Project.local_update accepts one identified fact, updates the project head and then its low-rank factors. Snapshot/restore tests state isolation. No model checkpoint is bundled.

The example exercises tensor interfaces directly. Its generated features have no musical or physical interpretation. For the evidence-reading tests, inspect tests/test_cc_a11_waves.py alongside the three A11 modules it imports.

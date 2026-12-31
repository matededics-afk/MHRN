# Murmur Harmonic Relational Network
## What changes when a model can request another observation?

Máté Dedics · Research summary · 31 December 2026 · CC BY 4.0

A musical phrase can carry several overlapping relationships. This project asked whether a computational state built around phase, timing and concurrent signals could retain more than one plausible explanation and update those explanations selectively. Two experiments illustrate where the approach succeeded and where it failed.

### From representation to retrieval

The D series moved from explicitly specified operations to learned combinations and comparisons against simpler models. In D19, a bank of signal features was used to find earlier occurrences of musical material. The model learned weights over a designed representation. The experiment did not demonstrate that the model discovered those operations independently.

On 252 strong recurrences after deduplication, a 13-coordinate model recovered 192 (76.2%). A linear SVD baseline recovered 195 (77.4%). In a separate task, the model also had to decide whether to report a recurrence. Of 195 reports, 127 were strong matches (65.1%). This measures the quality of reported matches. Its denominator differs from the 252 reference events. Earlier exposure to the collections limits claims about generalisation.

### From adaptation to evidence use

The A series examined reversible learning, selection of informative observations and retention of viable alternatives. A12 crossed three binary experimental factors in eight branches, each with three initialisations. Across 128 new families, after 16 examples, accuracy on individual bits of unseen targets rose from 49.12% without local updates to 57.43% with updates. The paired improvement calculated before rounding was 8.32 percentage points (reported 95% interval 6.10–10.51). Squared probability error deteriorated slightly. Better discrete predictions did not establish better calibration.

A stricter paired experiment asked whether the model preserved exactly the explanations still consistent with a discriminating measurement. None of the 910 pairs reaching that measurement satisfied the immediate exact-set criterion on both sides. This is a joint criterion. It does not imply that every individual prediction was wrong.

### Interpretation and reproducibility

These results support local adaptation on the tested tasks. They do not establish a general advantage over linear methods or reliable scientific reasoning. A useful next test would score observation selection separately from the update made after a correct observation, holding the initial hypotheses fixed.

Evidence in both repository editions: pool/mhrn/D19/ZENE.md, pool/mhrn/D19/FORRASOK.md, pool/mhrn/CogniCore/development/A12/handoff/A12-MERLEG.md and A12-MODSZERTAN.md. The numbers are from the archived experiments. No retraining was performed for this summary.

Suggested attribution: Máté Dedics, MHRN research summary, 2026.12.31, https://creativecommons.org/licenses/by/4.0/.

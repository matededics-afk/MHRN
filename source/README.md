# MHRN · Selected source and tests

These 14 files are unchanged copies from the 2026.12.31 research archive. This directory is a flat reading guide. To run experiments, extract [MHRN-2026.12.31.zip](../MHRN-2026.12.31.zip) and keep its package layout. Some experiments require external data or checkpoints that are excluded from this release.

| Question | Read in order | Original directory in the archive |
| --- | --- | --- |
| D19 · How are relations represented and learned? | [Geometry](geometry.py), [network](network.py), [motifs](motifs.py), [deduplication](unique.py) | `mhrn/d19/` |
| A9 · What operations does the kernel expose? | [Kernel](kernel.py) | `mhrn/cognicore/a9/` |
| A11 · How is evidence handled? | [Claims](claims.py), [counterpoint](counterpoint.py), [resonance](resonance.py) | `mhrn/cognicore/a11/` |
| A12 · How is the operator core trained? | [Core](core.py), [curriculum](course.py), [fitting](fit.py), [training](train.py) | `pool/mhrn/CogniCore/development/A12/source/` |
| What behavior do the tests check? | [D19](test_d19.py), [A11 waves](test_cc_a11_waves.py) | `tests/` |

Code is licensed under MPL 2.0. This guide is licensed under CC BY 4.0. See the [research report](https://doi.org/10.5281/zenodo.25838937) for context.

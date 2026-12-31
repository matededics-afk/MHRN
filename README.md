# MHRN · Murmur Harmonic Relational Network

Máté Dedics · D00–D19 and A0–A12 · 2026.12.31

[Research report on Zenodo](https://doi.org/10.5281/zenodo.25838937) · [English summary](RESEARCH_SUMMARY.md) · [Citation](CITATION.cff)

Can a model use the relationships between simultaneous signals to predict what happens next? Can it update an explanation without losing other possibilities that still fit the evidence?

## Findings

- **Music retrieval.** On 252 strong recurrences, the expanded D19 representation recovered 192 and the linear baseline recovered 195.
- **Local learning.** Across 128 new families, after 16 examples the A12 paired gain in bit accuracy was 8.32 percentage points. Squared probability error deteriorated slightly.
- **Selective evidence use.** None of 910 pairs reaching a discriminating measurement retained exactly the valid explanation set on both sides immediately afterwards.

## Explore the experiments

Download **MHRN-2026.12.31.zip** and extract it into an empty directory. Open INDEX.md for the early experiments and A-SERIES.md for the later studies. Most notes are in Hungarian. Source is under mhrn/ and tools/. The A12 model is in pool/mhrn/CogniCore/development/A12/source/core.py. Run python verify_release.py from the extracted root to verify the manifest.

This is a research source and documentation release. It omits model weights, training snapshots, external data, feature banks, private handoffs, the product brief and raw logs. Historical links and tests can depend on absent inputs. No ready-to-run pretrained model is included.

## Reuse

Original code is licensed under MPL 2.0. Original documentation is licensed under CC BY 4.0. See [LICENSE](LICENSE) and [external credits](THIRD_PARTY_NOTICES.md). The linked DOI identifies the report only.

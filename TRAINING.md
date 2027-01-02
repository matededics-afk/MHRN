# Two experiments with different purposes

## Historical A12 design

M index = A + 2T + 4D. A selects wave (0) or operator (1), T matched (0) or structured (1) loss, D one (0) or four (1) transitions. Each of the eight arms used seeds 17, 43 and 89. Varying K at inference is a separate intervention.

The 512 updates per main run comprised four passes over 1,024 pretraining projects in batches of 16 followed by four passes over 512 meta-training projects in batches of eight. Each stage has 256 updates. Keep quartets intact, permute groups with NumPy seed + 643 and rotate support lengths 1, 4 and 16 in the meta stage. Every fourth update adds 0.25 times the replay loss on 16 roots. Checkpoints at steps 0, 128, 256, 384 and 512.

Use FP32 and AdamW (betas 0.9/0.999, epsilon 1e-8, weight decay 0.0001, gradient norm cap 1). Reset the optimizer between phases, changing the learning rate from 0.0003 to 0.0001. Initialize operator matrices by signed QR scaled by 0.1. The local head and B factors start at zero. See Core.fresh and init for the other parameters.

Ignore missing labels. The pretraining objective averages four-class cross-entropy, mean binary cross-entropy of two marginal bits and an auxiliary disagreement loss. Meta-training uses binary class cross-entropy after chronological support. The local updates use step size 0.01, head first, then factors, differentiating through support during meta-training. T1 adds 0.25 times the sum of nuisance-pair Jensen–Shannon divergence, supervised loss on differing pairs and a conditional bit term where available.

For exact historical logic see source/train.py, fit.py, course.py and origin.py under pool/mhrn/CogniCore/development/A12 in the [original archive](https://github.com/matededics-afk/MHRN/releases/tag/2026.12.31). The original roots, teacher responses, trial locks and resume states are unavailable in this kit.

## Runnable example

EXAMPLES/train.py draws 48 independent eight-dimensional Gaussian vectors with seed 18 and pads the remaining input coordinates with zero. The label is 1 when the first two coordinates sum to a positive number. Use the first 24 for 12 global AdamW steps on binary cross-entropy, the next 16 for sequential local updates and the final eight only to probe changes. Seed 17 initializes both cores. A0 uses K=1 and A1 uses K=4 to exercise both paths. These runs confound A and D and are unsuitable for ranking architectures. A lower training loss only checks that optimization works.

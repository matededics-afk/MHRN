# MHRN reproducibility supplement · 2027.01.02

[GitHub](https://github.com/matededics-afk/MHRN) · [Hugging Face](https://huggingface.co/matededics/MHRN) · [December research report](https://doi.org/10.5281/zenodo.25838937)

Download **MHRN-Repro-2027.01.02.zip** from this repository and extract into an empty directory. This standalone supplement includes the A12 core, its required A9 modules, seven A11 tests, synthetic training and aggregate results. No account, external corpus, pretrained weights or private run directory is needed after dependency installation.

ZIP SHA-256 008948d43f4c9e005cc56fe683a2ed4bbf36cf5d0777fa3927de4793c140fa5e 

## Clean check

Use CPython 3.12 on Windows x64. From the extracted directory run

~~~powershell
python check_clean.py
~~~

This creates a temporary virtual environment, installs requirements-lock.txt using PyPI and the PyTorch CPU index, runs pip check and starts verify.py. If the exact wheels are unavailable online, pass a trusted local wheel directory containing all 12 locked distributions as the only argument. The offline path was tested with Python 3.12.14 and cached wheels. Online availability of historical builds is unverified. Wheels are not redistributed.

For an existing environment with the pinned packages, run these separately

~~~powershell
python -I -B verify.py
python -I -B EXAMPLES/train.py
~~~

## What a pass establishes

- The files match the internal SHA-256 manifest. The test recomputes 35 point estimates from 120 grouped counts and two changes from 1,024 family-by-arm rows.
- After 16 examples, paired bit accuracy moves from 49.1170% to 57.4341% (+8.3171 percentage points). Brier error rises from 0.256938 to 0.264031. Lower error is better.
- Seven wave tests pass. Each core trains on synthetic input, updates a local state without changing the global model and restores its previous predictions. Two separate processes must agree at the displayed precision.
- The example is a functional check. It cannot regenerate historical predictions, confidence intervals, the 0/910 evidence result or the music experiments from raw data. The December archive remains the historical source. Its private handoff links are unnecessary here.

## Reading order inside the extracted ZIP

1. Architecture — ARCHITECTURE.md
2. Training — TRAINING.md
3. Tables and conventions — RESULTS/README.md
4. Next experiments — CONTINUATION.md

Original software is under MPL 2.0. Original documentation and the selection and arrangement of the aggregate tables are under CC BY 4.0 to the extent applicable. Credit Máté Dedics, MHRN, 2027.01.02. See AUTHORS.md, MPL-2.0.txt and CC-BY-4.0.txt. Third-party dependencies retain their own licenses.


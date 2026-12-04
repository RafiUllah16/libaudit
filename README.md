# LibAudit — self-supervised auditor for mislabelled MS/MS library spectra

Public MS/MS reference libraries train almost every metabolite-annotation model, yet some entries carry the
wrong structure, the wrong adduct, or a spectrum that cannot come from the labelled molecule.
Existing cleaning pipelines mostly validate **metadata**. LibAudit asks a different question:

> Is this spectrum physically and statistically consistent with the structure it is labelled with?

There is no ground truth for "this entry is wrong", so LibAudit is **self-supervised**: it injects realistic
label errors into copies of real spectra, learns to detect them, reports cross-validated detection quality per
error type, and then ranks the *real* entries by suspicion — with a human-readable reason for each flag.

**Kaggle notebook (runs end-to-end, ~3.5 min CPU):**
https://www.kaggle.com/code/raffiiullah/libaudit-self-supervised-auditor-for-mislabelled

## Evidence signals

| signal | catches |
|---|---|
| precursor ppm error (structure + adduct vs measured m/z) | wrong structure, wrong adduct |
| fragment explainability (intensity explained by sub-formulas of the labelled formula, RDBE-checked) | fragments impossible for the formula |
| intensity above the precursor | contamination, wrong precursor |
| replicate consistency (leave-one-out cosine to other spectra of the same InChIKey-14 + adduct) | isomer swaps, mix-ups |
| cross-structure conflict (near-identical spectrum at the same m/z labelled with another formula) | duplicated spectra with conflicting labels |

## Injected error types

* **near_isobar** – structure replaced by one with a different formula within 0.05 Da
* **isomer_swap** – structure replaced by another with the *same* formula (invisible to mass)
* **adduct_mislabel** – adduct field changed, e.g. [M+H]+ ↔ [M+Na]+, [M-H]- → [M+Cl]-

A HistGradientBoosting classifier is trained on the signals; scores are out-of-fold with **GroupKFold by
InChIKey-14**, so no structure is in both train and test folds.

## Results (Enveda CASMI 2026 training library)

Library: 2,539,608 spectra / 275,810 structures from 11 source libraries.
Audit sample: 80,000 spectra / 23,565 structures (≤4,000 structures per source, ≤8 spectra each),
plus 4,800 injected errors.

| error type | n injected | ROC-AUC (all signals) | best single signal |
|---|---|---|---|
| near_isobar | 1,913 | **0.992** | ppm error 0.902 |
| isomer_swap | 1,202 | **0.823** | replicate cosine 0.735 |
| adduct_mislabel | 1,685 | **0.997** | ppm error 0.995 |
| **overall** | 4,800 | **0.951** | — |

The isomer-swap row is the interesting one: mass and formula carry no information (AUC ≈ 0.52), so detection
comes from spectral replicate consistency, and the combined model adds ~0.09 AUC over the best single signal.

Flag rates on the real entries are low (0–0.5 % per source library at the threshold of the median injected-error
score), and each flagged entry comes with reasons, e.g.

```
massbank  IJFXRHURBJZNAO [M-H]-  precursor -177 ppm from labelled structure; only 37% of fragment intensity
          explainable by C7H6O3; cosine 0.07 to its own replicates; near-identical (0.92) to a spectrum
          labelled with another formula
```

## Outputs

* `libaudit_suspects.csv` – top 500 real entries ranked by suspicion, with reasons
* `libaudit_library_summary.csv` – flag rate and median signals per source library
* `libaudit_report.json` – all AUCs
* `libaudit_overview.png`

## Limitations

* Very large ppm errors on top suspects often reflect adducts or charge states the label does not encode
  (e.g. in-source fragments, multiply charged ions) rather than a wrong structure; these are reported as
  inconsistencies to review, not as confirmed errors.
* Synthetic errors define what "wrong" looks like; real error types outside the three injected kinds
  (e.g. wrong collision energy, mixed spectra) are only caught to the extent the signals respond to them.
* The audit runs on a stratified sample; scaling to the full library is a matter of runtime, not method.

## Run

```bash
pip install -r requirements.txt
LA_TRAIN=path/to/train.parquet python libaudit.py
```

Optional environment variables: `LA_MAX_SPECTRA` (80000), `LA_STRUCT_PER_LIB` (4000),
`LA_SPEC_PER_STRUCT` (8), `LA_CORRUPT_FRAC` (0.06), `LA_OUT` (output folder).

## Author

Rafi Ullah — [GitHub](https://github.com/RafiUllah16) · [Kaggle](https://www.kaggle.com/raffiiullah)

License: Apache 2.0

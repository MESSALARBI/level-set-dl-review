# Uncertainty-guided level-set refinement: experiments (v2.1-cmpb)

Code and results for the paper *When does uncertainty-guided level-set refinement help deep segmentation? Oracle gates and limited training data in brain tumour MRI* (M. Larbi, A. Rouini; LIMAIA, Ziane Achour University of Djelfa), revised for Computer Methods and Programs in Biomedicine.

v2.1-cmpb is the version used in the revised manuscript. It adds to v2.0-cmpb the experiment run for the revision (phase 3): every patient evaluated with seeded MC dropout, a second N = 210 U-Net trained with 4000 steps, and error-detection metrics (AUROC, AUPRC, ECE) of the uncertainty maps.

## Data

BraTS 2021 (1251 patients), whole tumour. The data are not included here: download them from the RSNA-ASNR-MICCAI BraTS 2021 challenge.

## Contents

| Path | What it is |
|---|---|
| `phase1/phase1_oracle_limited_data.ipynb` | Phase 1 notebook (Colab or Kaggle): trains the U-Nets (N = 5, 10, 25, 50), runs MC-dropout inference and LSMSC refinement under oracle, variance, entropy and random gates |
| `phase1/phase1_split.json` | Patient lists: case-study split (seed 2026), new test set (seed 2027) and the training subsets |
| `phase1/exploratory_ids.txt` | The 120 exploratory patients excluded from the new test set |
| `phase1/results/` | Phase 1 results as first submitted (32 patients unseeded); superseded by `revision/results_phase1_seeded.csv` |
| `phase2/code/`, `phase2/results/` | Phase 2: six update rules × oracle / variance-25% gates |
| `phase3/code/` | Phase 3 scripts (run in order `p3_1` … `p3_6`, Kaggle T4): seeded rerun, N = 210 model with 4000 steps, uncertainty metrics |
| `phase3/results/results_phase1_rerun.csv` | Seeded phase-1 results for the 32 rerun patients and for the new N = 210 (4000 steps) model |
| `phase3/results/results_phase3_p2.csv` | Phase-2 variants on the N = 210 (4000 steps) model |
| `phase3/results/uq_metrics.csv` | Per patient and model: AUROC and AUPRC of variance and entropy as error detectors (brain and refinement region R), ECE |
| `phase3/results/training_exposure.csv` | Training slices, optimisation steps and passes per slice for every U-Net (Table 5) |
| `phase3/results/training_log_N210_s4k.csv` | Training loss of the new N = 210 model |
| `revision/results_phase1_seeded.csv` | Phase 1, all 75 patients seeded: the results reported in the revised paper |
| `revision/stats_phase1_seeded.csv`, `stats_phase1_effect_sizes.csv`, `stats_phase2_effect_sizes.csv` | Statistics, effect sizes and HD95 (Table 7) |
| `revision/stats_N210_s4k_phase1.csv`, `stats_N210_s4k_phase2.csv` | Statistics for the N = 210 (4000 steps) model (Section 4.8) |
| `revision/fixed_broken_oracle.csv`, `fixed_broken_per_patient_oracle.csv` | Corrected and broken voxel counts (Table 6) |
| `revision/uq_metrics_test.csv`, `uq_summary.csv` | Uncertainty metrics on the test set (Table 8) |
| `figures/` | Figures of the revised paper |

The weights of the new model, `N210_s4k.pt` (31 MB), are attached to the release as a separate file.

## Software

- `ugls.py` sha256: `5c906d5c71f21b75f4d2b212cefad59059f041ba4fab87e8eb25f1206d257a45` (repository commit 506350f), the same in phases 2 and 3.
- `N210_s4k.pt` sha256: `de25afbfe11abbcc508f3102494f00ea9014b1f5ef52986b1bd8ae458b9035a4`.
- PyTorch 2.11 (CUDA 13.0), NumPy 2.1.3, on an NVIDIA T4 (Kaggle).

## Reproducibility notes

- 2-D U-Net with Dropout2d p = 0.2, MC dropout T = 10, 4000 training steps per model (N = 5 to 50, and N = 210 in phase 3). The case-study reference model (`unet_WT.pt` in this repository) received 15,062 steps.
- MC-dropout seed per patient and model: `SEED_NEW*100000 + int(pid)*100 + k`, k = index of the model (k = 11 for the N = 210, 4000-step model).
- The first 32 patients of phase 1 were originally run before this seeding was added. Phase 3 reran them with seeds. Rerunning the 43 already-seeded patients in the same session reproduced the U-Net outputs exactly (473 patient–model pairs, largest Dice difference 0). Replacing the unseeded runs changed no phase-1 ΔDice by more than 0.00013 and no significance after Holm correction.

# Level set and deep learning hybrids for medical image segmentation: review data and case study

This repository accompanies the review article

> M. Larbi, A. Rouini, *From Active Contours to Deep Networks: A Review of Level Set and Deep Learning Hybrids for Medical Image Segmentation* (submitted to Medical & Biological Engineering & Computing).

It contains the screening data of the systematic literature search and the code and results of the BraTS 2021 case study (Section 6 of the article).

## Contents

```
data/
  search_strings.txt               verbatim Lens.org queries and citation-tracking protocol
  screening_865_records.csv        all screened records (original query, extended query, citation tracking) with decisions and reasons
  included_studies.csv             the 355 included studies with hybrid family, organ and modality
  second_screener_sample_50.csv    random sample of 50 records screened independently by the second reviewer
  (screening_449_records.csv and included_214_studies.csv: first-round files, kept for traceability)
code/
  ugls.py                          level set models: DRLSE, Chan-Vese, LSMSC and uncertainty-guided LSMSC, Dice, HD95
  case_study_colab.ipynb           full case study (Google Colab)
  case_study_kaggle.ipynb          same notebook adapted to Kaggle
results/
  split.json                       BraTS 2021 patient IDs of the 210 training, 30 validation and 60 test patients
  best_params.json                 parameters selected on the validation patients
  table_case_study.csv             Table 2 of the article, with and without largest-connected-component post-processing
  test_results_per_patient.csv     3-D Dice and HD95 per test patient, method and target (with and without LCC)
  validation_tuning.csv            parameter search on the 15 validation patients
  gate_vs_errors.csv               share of U-Net errors inside the uncertainty gate (validation)
  training_log_WT.csv / _ET.csv    training loss per epoch of the two final U-Nets
  exploratory_training_log_WT.csv  exploratory run on 120 other patients (validation Dice per epoch)
  figure_case_study.png            qualitative example (Fig. 6 of the article)
figures/
  Fig6_case_study.png, FigS1_training.png
requirements.txt                   package versions used for the case study
```

The trained U-Net weights (`unet_WT.pt`, `unet_ET.pt`, about 30 MB each) are attached to the GitHub release **v1.0** of this repository.

## Literature search

- Sources: Lens.org (original query 29 November 2026, extended query 1 December 2026) and forward citation tracking in OpenAlex; journal articles, conference papers and book chapters, 2015-2026. Query strings in `data/search_strings.txt`.
- 865 records screened (449 original, 376 extended query, 40 citation tracking), 510 excluded, 355 included.
- The 416 records of the update were screened and classified jointly by both authors, by consensus.
- Exclusion codes: E1 review or survey; E2 level set only as a baseline, or one component missing; E3 level set segments and the network only classifies; E4 not medical imaging.
- The column `AI suggestion` holds the initial suggestion of an AI assistant (Claude, Anthropic). Every decision in `Decision (authors)` was made by the authors.
- Hybrid families: A post-processing or initialisation; B learned level set parameters; C level set energy as training loss; D evolution unrolled into network layers; E uncertainty-guided refinement; F level set produces training labels. Studies in two families are listed with both (for example `A;D`).

## Case study

- Data: BraTS 2021 training set (RSNA-ASNR-MICCAI). The data are not redistributed here; the notebooks download them from Kaggle (`dschettler8845/brats-2021-task1`), which requires a Kaggle account.
- Protocol: 300 patients drawn with seed 2026, split by patient 210 / 30 / 60. One 2-D U-Net with MC dropout per target (whole tumour on FLAIR, enhancing tumour on T1-Gd). Parameters chosen on 15 validation patients; test set evaluated once.
- Running: open `code/case_study_colab.ipynb` in Google Colab, select a T4 GPU and run all cells. Trained models and results are written to `MyDrive/UG_LSMSC/final/`, and an interrupted run resumes where it stopped.
- Reproducing Table 2 without retraining: download `unet_WT.pt` and `unet_ET.pt` from release v1.0, put them in `MyDrive/UG_LSMSC/final/`, and run the notebook; it detects the weights and skips training. The patient split is rebuilt from the seed and can be checked against `results/split.json`.
- Retraining from scratch follows the same protocol, but GPU non-determinism can change the last decimals.

## Citation

If you use these data or code, please cite the article above (full reference to be added on publication).

## License

Code: MIT License (see `LICENSE`). Screening data: CC BY 4.0. BraTS 2021 data remain under their own terms.

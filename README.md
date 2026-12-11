# Level set and deep learning hybrids for medical image segmentation: data, code and results

This repository holds the data, code and results of three related studies by M. Larbi and A. Rouini (Ziane Achour University of Djelfa, Algeria):

| Study | Status | Where |
|---|---|---|
| Review and BraTS 2021 case study | submitted to *Biomedical Signal Processing and Control* (BSPC-D-26-25754) | `data/`, `code/`, `results/`, `figures/`; weights in release **v1.0** |
| Uncertainty-guided level-set refinement with oracle gates and limited training data | submitted to *Computer Methods and Programs in Biomedicine* (CMPB-D-26-10525) | `cmpb/`, identical to release **v2.1-cmpb** |
| Slice-position shortcut in BraTS tumour detection | under review (journal not named during double-blind review) | `position-shortcut/` |

All three use the same BraTS 2021 patient split (`results/split.json`).

## 1. Review and case study (BSPC)

> M. Larbi, A. Rouini, *From Active Contours to Deep Networks: A Review of Level Set and Deep Learning Hybrids for Medical Image Segmentation* (submitted to Biomedical Signal Processing and Control, BSPC-D-26-25754).

It contains the screening data of the systematic literature search and the code and results of the BraTS 2021 case study (Section 6 of the article).

### Contents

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
  table_case_study.csv             Table 3 of the article, with and without largest-connected-component post-processing
  test_results_per_patient.csv     3-D Dice and HD95 per test patient, method and target (with and without LCC)
  validation_tuning.csv            parameter search on the 15 validation patients
  gate_vs_errors.csv               share of U-Net errors inside the uncertainty gate (validation)
  training_log_WT.csv / _ET.csv    training loss per epoch of the two final U-Nets
  exploratory_training_log_WT.csv  exploratory run on the first 120 of the 210 training patients (none in the validation or test sets); validation Dice per epoch
  figure_case_study.png            qualitative example (Fig. 6 of the article)
figures/
  Fig6_case_study.png, FigS1_training.png
requirements.txt                   package versions used for the case study
```

The trained U-Net weights (`unet_WT.pt`, `unet_ET.pt`, about 30 MB each) are attached to the GitHub release **v1.0** of this repository.

### Literature search

- Sources: Lens.org (original query 29 November 2026, extended query 1 December 2026) and forward citation tracking in OpenAlex; journal articles, conference papers and book chapters, 2015-2026. Query strings in `data/search_strings.txt`.
- 865 records screened (449 original, 376 extended query, 40 citation tracking), 510 excluded, 355 included.
- The 416 records of the update were screened and classified jointly by both authors, by consensus.
- Exclusion codes: E1 review or survey; E2 level set only as a baseline, or one component missing; E3 level set segments and the network only classifies; E4 not medical imaging.
- The column `AI suggestion` holds the initial suggestion of an AI assistant (Claude, Anthropic). Every decision in `Decision (authors)` was made by the authors.
- Hybrid families: A post-processing or initialisation; B learned level set parameters; C level set energy as training loss; D evolution unrolled into network layers; E uncertainty-guided refinement; F level set produces training labels. Studies in two families are listed with both (for example `A;D`).

### Case study

- Data: BraTS 2021 training set (RSNA-ASNR-MICCAI). The data are not redistributed here; the notebooks download them from Kaggle (`dschettler8845/brats-2021-task1`), which requires a Kaggle account.
- Protocol: 300 patients drawn with seed 2026, split by patient 210 / 30 / 60. One 2-D U-Net with MC dropout per target (whole tumour on FLAIR, enhancing tumour on T1-Gd). Parameters chosen on 15 validation patients; test set evaluated once.
- Exploratory run: drawn with the same seed 2026, it used the first 120 of the 300 shuffled patients, that is the first 120 of the 210 training patients; none of them is in the validation or test sets.
- Running: open `code/case_study_colab.ipynb` in Google Colab, select a T4 GPU and run all cells. Trained models and results are written to `MyDrive/UG_LSMSC/final/`, and an interrupted run resumes where it stopped.
- Reproducing Table 3 without retraining: download `unet_WT.pt` and `unet_ET.pt` from release v1.0, put them in `MyDrive/UG_LSMSC/final/`, and run the notebook; it detects the weights and skips training. The patient split is rebuilt from the seed and can be checked against `results/split.json`.
- Retraining from scratch follows the same protocol, but GPU non-determinism can change the last decimals.

## 2. Oracle gates and limited training data (CMPB)

> M. Larbi, A. Rouini, *When does uncertainty-guided level-set refinement help deep segmentation? Oracle gates and limited training data in brain tumour MRI* (submitted to Computer Methods and Programs in Biomedicine, CMPB-D-26-10525).

The version used in the submitted article is release **v2.1-cmpb**. Its attached file `ug-lsmsc-v2.1-cmpb.zip` holds the code, the patient lists and the per-patient results; the folder `cmpb/` of this repository holds the same files, unzipped, for direct browsing.

- `ug-lsmsc-v2.1-cmpb.zip`, sha256 `73331783f2055f0548d0fefd28636bf0a96eeaab5c716ba64fb023ff5a359b09`
- `N210_s4k.pt` (weights of the N = 210 U-Net trained with 4000 steps, attached to the same release), sha256 `de25afbfe11abbcc508f3102494f00ea9014b1f5ef52986b1bd8ae458b9035a4`
- `ugls.py` (the same in `code/` and `cmpb/`), sha256 `5c906d5c71f21b75f4d2b212cefad59059f041ba4fab87e8eb25f1206d257a45`

Patient sets, in `cmpb/phase1/phase1_split.json`:

- `test`: the 60 test patients, drawn with seed 2027 from the 951 BraTS 2021 patients outside the 300 of the case study (cell 9 of `cmpb/phase1/phase1_oracle_limited_data.ipynb`, which stops if any of them is in the case-study split).
- `val`: the first 15 case-study validation patients.
- `train_subsets`: the training sets of 5 to 50 patients, drawn from the 210 case-study training patients.
- `case_study`: the 210 / 30 / 60 split, identical to `results/split.json`.

Some texts inside the zip and in `cmpb/` were written before the first submission and are out of date: the README of the release speaks of the "revised manuscript" and of an experiment "run for the revision", and the header of the phase-1 notebook cites the review as MBEC-D-26-05530. The files themselves are left unchanged so that they match the release; the current references are those given here. The earlier release v2.0-cmpb is kept for traceability.

## 3. Slice-position shortcut (under review)

The folder `position-shortcut/` holds the code and results of a third study on BraTS 2021; its own `README.md` describes it. Its networks (70 ResNet-18 and 24 DenseNet-121) are trained on subsets of the 210 training patients of `results/split.json`. Its 100 test patients come from outside that 300-patient split; five of them are also among the 60 CMPB test patients in `cmpb/phase1/phase1_split.json`. Article reference to be added on publication.

## Citation

If you use these data or code, please cite the corresponding article (full references to be added on publication).

## License

Code: MIT License (see `LICENSE`). Screening data: CC BY 4.0. BraTS 2021 data remain under their own terms.

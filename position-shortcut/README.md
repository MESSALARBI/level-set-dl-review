# Slice-position shortcut in BraTS tumour detection

Code and results of an experiment on BraTS 2021. Article reference to be added on publication.

## Check the numbers (no GPU, no images)

```
pip install -r requirements.txt
python code/reproduce.py
```

From the saved outputs of the 70 networks, this recomputes the primary comparison, the exploratory analyses and Figures 3-4 in under two minutes. It stops with an error if a checked number differs from `results/exp1/result.json` or from the article. The two network-free references (location map, random weights) are read from the saved results.

## Contents

```
code/
  exp0_slice_position.ipynb   experiment 0: tumour presence from slice position alone
  exp1_colab.ipynb            experiment 1: 70 networks (Google Colab)
  exp1_kaggle.ipynb           same experiment, continued on Kaggle
  exp2_kaggle.ipynb           experiment 2: 24 DenseNet-121 networks (Kaggle), with its result cell
  reproduce.py                statistics and Figures 3-4 from the saved outputs
  sensitivity.py              sensitivity analyses (Table 6 and Online Resource 1), chosen after the primary results
results/exp0/
  result.json                 position-only AUC, AUC after height matching, decision
  auc_table.csv               Table 4 of the article
  matched_counts.csv          slices left after height matching at each N
results/exp1/
  protocol.json               settings saved before training (7 December 2026, 21:00:46 UTC)
  test_patients.json          BraTS IDs of the 100 test patients
  test_slices.csv             test slices: patient, height, brain and tumour area, label
  test_index.npz              rows of test_slices.csv with tumour removed (V), filled as control (FN) and explained (EXPL)
  removal_info.json           counts for tumour removal
  runs/ARM_Nxxx_sS.npz        one file per network: outputs on all test slices (test), after tumour removal (removed),
                              on filled control slices (filled), and scores per explained slice for each map
                              (column 0: pixel AUC, the one used; column 1: peak inside tumour)
  runs/random_sS.npz          the same map scores for networks with random weights
  results_by_N.csv            values and 95% intervals by arm and training size
  result.json                 primary comparison and conclusion
results/exp2/                 same files as exp1 for DenseNet-121 (result.json: pre-set verdict and all outcomes)
results/sensitivity/           output of sensitivity.py
figures/                      Figures 1, 3 and 4 of the article
```

## Data

BraTS 2021 images are not included. The notebooks download them from Kaggle (`dschettler8845/brats-2021-task1`). The 210 training patients are listed under `train` in this repository's `results/split.json`; the test patients come from outside that 300-patient split.

## Notes

- Experiment 2: all 24 networks in one Kaggle run (PyTorch 2.11). An earlier interactive run stopped after ten networks and was discarded unseen.
- Fifty-eight networks were trained on Google Colab (PyTorch 2.14). The twelve with seed 4 and N >= 10 were trained on Kaggle (PyTorch 2.11).
- Notebook headings and messages were translated to English after the experiments; calculations are unchanged. Notebooks are stored without outputs.
- Network weights were not kept. Retraining follows the same protocol, but GPU non-determinism can change the last decimals.

## License

Code: MIT (see `LICENSE` in the repository). BraTS 2021 data remain under their own terms.

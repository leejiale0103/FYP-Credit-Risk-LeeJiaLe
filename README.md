# Fairness-Aware and Explainable Credit Risk Prediction Using Machine Learning

**Lee Jia Le (22055636)** · Bachelor of Information Systems (Honours) (Data Analytics), Sunway University  
**Supervisor:** Associate Professor Dr Selina Low Yeh Ching · Capstone Project 2, final submission (24 December 2026)

**Live website:** https://leejiale0103.github.io/FYP-Credit-Risk-LeeJiaLe/ (the Credit risk model explorer, served by GitHub Pages from `docs/`)

This repository holds the system files for the final report: the source code, the dataset, every exported result, the interactive website and the system design. Seven models (Logistic Regression, Decision Tree, Random Forest, XGBoost, Explainable Boosting Machine, CatBoost and a soft-voting ensemble) are compared on the Statlog German Credit data for predictive performance, explainability and group fairness.

## Contents

| Folder / file | What it contains |
|---|---|
| `notebooks/CP2_Final_Colab.ipynb` | Complete pipeline: data preparation, leakage-safe comparison of no balancing, SMOTENC (training folds only) and class weights, 18 Optuna tuning searches, the seven models, two decision rules, the single test evaluation with bootstrap intervals, SHAP and LIME explanations, and the fairness analysis. Runs in Google Colab in about 45–60 minutes. |
| `notebooks/CP2_Extra_Models_Colab.ipynb` | Ten additional classifiers and the search over 6,868 ensembles (report Appendix B). About 15 minutes. |
| `data/` | Statlog (German Credit) data from the UCI Machine Learning Repository (Hofmann, 1994): `german.data` (used by the notebooks), `german.data-numeric` and the original description `german.doc`. |
| `results/final_run/` | Everything exported by the final run: `tables/` (48 CSV tables), `figures/` (34 figures), `tuned_parameters.json`, `environment.json` (library versions) and `study_manifest.json`. |
| `results/extra_models/` | Outputs of the extra-models notebook (`Figure_D1_All_Models_AUC.png` is Figure B.1 of the report). |
| `results/added_cells_outputs/` | Outputs of three cells added to the main notebook after its full run: paired ROC-AUC bootstrap (Section 7), worked examples (Section 8.1) and website data (Section 9.2). They were computed from the saved predictions and tuned settings of that run; refitting the final models from `tuned_parameters.json` reproduced the saved test predictions exactly. |
| `website/index.html` | The interactive project website (Credit risk model explorer). A single self-contained file: download it and open it in any modern browser, no installation needed. |
| `docs/index.html` | The same website file, published by GitHub Pages at the live link above. |
| `system_design/System_Design.pdf` | System design and architecture overview. |
| `requirements.txt` | Library versions recorded by the final run. |

File numbers in `results/` follow the notebook sections, not the report's table and figure numbers.

## How to reproduce the results

1. Open `notebooks/CP2_Final_Colab.ipynb` in Google Colab (File > Upload notebook).
2. Select **Runtime > Run all**. The notebook downloads `german.data` from UCI; if the download fails it asks you to upload `data/german.data`.
3. The run writes `CP2_final_results.zip` with all tables and figures. The random seed is 42 throughout.

To get the same numbers as the report, install the versions in `requirements.txt` first (`pip install -r requirements.txt`); newer library versions can change results slightly.

## Key design choices

- 80:20 stratified split: 800 training applicants for every choice (tuning, imbalance strategy, ensemble members, thresholds) and 200 test applicants used once, at the end.
- SMOTENC runs inside the imbalanced-learn pipeline, so synthetic applicants are created only in training folds; validation folds and the test set keep the real 70:30 class mix.
- Fairness is assessed for age (under 25 vs 25 and over), sex and foreign-worker status with independence, separation and sufficiency measures, bootstrap intervals, a proxy analysis and controlled experiments.

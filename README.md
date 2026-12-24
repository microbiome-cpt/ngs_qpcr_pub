# qPCR and 16S rRNA sequencing of the human gut microbiota

Code and data for *Comparison of qPCR and 16S rRNA NGS for Quantitative Analysis of Human Gut Microbiota*.

## Repository structure

```text
datasets/                 Study data and sample metadata
ML/
  ML_testing_subsets/     Classification datasets and cohort subsets
  ml_utils/               Python pipeline and classifier grids
  requirements.txt        Python dependencies
R/                        Statistical analysis and visualization
```

## Machine learning

The pipeline compares 15 classifier families for extraction kit and disease group classification using qPCR and 16S rRNA sequencing data. The [input files](ML/ML_testing_subsets/) include multiple subsets of the same cohorts.

### Installation

Start in the repository root with Conda installed.

```bash
conda create -n micro-ml -c conda-forge python=3.12.6 -y
conda activate micro-ml
python -m pip install -r ML/requirements.txt
cd ML
```

### Run one dataset

Run the full [model search](ML/ml_utils/models.py) on the independent qPCR CE cohort (46 patients, one sample per kit per patient). Run all examples from `ML/`.

```bash
python -m ml_utils.model_selection --data ML_testing_subsets/pcr.met.CE.csv --norm log10 --shap --output-root ../results/CE
```

Open `../results/CE/pcr_met_CE/report.json` to review the models selected in each fold. Omit `--shap` to skip SHAP calculations.

### Batch processing

To classify disease groups using both NGS taxonomies, pass both files in one command.

```bash
python -m ml_utils.model_selection --data ML_testing_subsets/rdp_rel.dis.merged.csv ML_testing_subsets/silva_rel.dis.merged.csv --norm CLR --shap --output-root ../results/NGS
```

Use `--data ML_testing_subsets` to process every CSV directly in that folder. Multiple modes such as `--norm NONE log10` run a separate search for each dataset and mode. Full searches use parallel CPU processing and can take considerable time. Use a fresh output directory for each run.

### Input data

For study files, the pipeline infers the target, grouping column and scoring rule. Keep [qPCR metadata](datasets/df.pcr.meta.csv) in place to map extraction IDs to patients. Paired CE samples share a `SampleID`.

For custom CSVs, use one row per sample, a class label, a patient ID shared by all samples from that patient, and nonnegative numeric abundance columns. Exclude unrelated numeric metadata with `--exclude-cols`. Age, BMI and sex are excluded by default.

Specify `--scoring` when the target or feature names do not follow the study conventions. For example, a disease dataset with columns `Outcome` and `PatientID` can use macro-averaged scores.

```bash
python -m ml_utils.model_selection --data custom.csv --target-col Outcome --id-col PatientID --scoring macro_pr_auc+macro_f1 --output-root ../results/custom
```

For binary class-specific scores, provide the exact positive label, e.g. `--scoring roc_auc+f1 --main_group Case`.

<details>
<summary>Command-line options and defaults</summary>

| Option | Default | Purpose |
|---|---|---|
| `--data` | Required | One or more CSV files or directories |
| `--output-root` | `msel_out` | Directory for results |
| `--target-col`, `--id-col` | `auto` | Outcome and patient grouping columns |
| `--norm` | `NONE` | One or more of `NONE`, `log10`, `CLR`, `DEICODE` |
| `--qpcr-scale` | `auto` | Set the qPCR input scale for `log10`: `auto`, `absolute` or `relative` |
| `--scoring` | `auto` | Model selection criterion |
| `--main_group` | Inferred | Positive class for binary reports and class-specific scoring |
| `--outer-folds`, `--inner-folds` | `5`, `3` | Number of validation and tuning folds |
| `--seed` | `42` | Random seed |
| `--skip-models` | None | Classifiers to omit, e.g. `--skip-models MLP SVC` |
| `--include-covariates` | None | Include selected demographics, e.g. `Age BMI Sex` |
| `--exclude-cols` | None | Additional columns to exclude, overriding explicit inclusion |
| `--corr-threshold` | `0.98` | Absolute Pearson correlation cutoff on CLR values |
| `--use-smote` | Off | Apply adaptive SMOTE to training samples |
| `--loo` | Off | Repeat model selection for each held-out patient |
| `--shap` | Off | Explain the final model’s class probabilities |

Run `python -m ml_utils.model_selection --help` for all options.

</details>

<details>
<summary>Preprocessing</summary>

The `log10` mode uses `log10(x + 1)` for absolute qPCR abundances and `log10(x + 10⁻⁶)` otherwise. The pipeline recognizes qPCR by the `PCR_` or `GE_GR_` feature prefix. In `auto` mode, it treats qPCR files with `_rel` in the filename as relative and all other qPCR files as absolute.

Preprocessing is fitted within each training split. For `NONE`, `log10` and `CLR`, the pipeline retains the most prevalent feature in each group of highly correlated features identified on CLR-transformed abundances.

DEICODE uses robust PCA instead of the correlation filter and projects held-out samples onto the training axes. Optional covariates are median-imputed and standardized. QDA uses PCA retaining 95% of the variance.

</details>

## Results

Each dataset has its own directory under `--output-root`. When multiple normalization modes are requested, results are grouped by mode first. A run with more than one dataset–mode combination also writes `all_datasets_outer_cv_summary.csv` at the output root.

| File | Contents |
|---|---|
| `*_outer_cv_summary.csv` | Outer-fold means, sample SDs and approximate 95% Student’s t intervals |
| `*_fold_distribution.csv` | Patient counts, class balance and overlap by split |
| `*_nested_oof_preds.csv` | Held-out predictions, labels, fold IDs and probabilities for each class |
| `metrics.json` | Metrics pooled across out-of-fold predictions, which may differ from fold means |
| `report.json`, `*_report.md` | Log transformation settings, selected models, scores and optional analyses |
| `best_params.json` | Final model and parameters selected on the full dataset |
| `*_feature_importances.csv` | Feature importance or coefficients, when supported by the model |
| `*_shap_all.csv`, `*_shap_top20.csv` | Full feature ranking and up to 20 leading features with `--shap` |

Check `N_folds` against `Total_folds` before reporting fold means. For binary tasks, `proba` is the positive-class probability and `p_<class>` gives each class probability.

## R Scripts

Executable R code for multivariate statistics and correlation analysis is provided in the `R` subfolder.

**Key features**:  
- All required packages are automatically installed on first execution.  
- No command-line arguments are needed — the pipeline automatically processes predefined datasets located in the `datasets` folder.  
- To run: `Rscript {script_name.R}` from the project root. Output will be generated in the current working directory.  
- **Prerequisite**: the `datasets` folder must be present in the same working directory as the script.

### statistics_pipeline.R

This script executes a comprehensive, end-to-end statistical and exploratory analysis of microbiome data, integrating multivariate testing, ordination, correlation, and diagnostic visualization in a single automated workflow.

**Performed analyses**:  
- Multivariate group comparison: PERMANOVA, MANCOVA, multivariate normality assessment  
- Ordination: PCoA, dbRDA, NMDS  
- Spearman rank correlation  
- Diagnostic and visualization: boxplots, ordination biplots, taxonomic composition profiles, etc.

### spearman_boxplot.R

Independent script for conducting Spearman rank correlation analysis with FDR adjustment between specified taxa across microbiome datasets, producing comprehensive result tables and tailored boxplots of absolute abundances.

**Key features**:  
- Automatic taxon matching by nomenclature across input files; no predefined datasets required.  
- Generates detailed correlation matrices (ρ, p-values, q-values) and publication-quality boxplots with statistical annotations.  
- Highly adaptable: user-defined data paths and taxon list enable application to external datasets.
# Supervised Learning Lab

**How do classification and regression models respond to different data structures, noise and training-set sizes?**

Supervised Learning Lab is an interactive study built on my COL2010 classification and regression homework at IIT Delhi. It compares decision boundaries on synthetic classification datasets and explores overfitting and regularization in polynomial regression. A Streamlit app lets you change experimental settings and inspect results across random seeds.

![Classification and regression benchmark results](results/summary.png)

## What the experiments show

The classification benchmark uses 160 training points, 200 validation points and 400 test points per run. The table shows mean test F1 across five seeds with a 50% class-1 share before label flips.

| Class geometry | Logistic regression | KNN | Linear SVM | RBF SVM | Decision tree | Random forest |
|---|---:|---:|---:|---:|---:|---:|
| Linear | 0.869 | 0.867 | 0.871 | 0.871 | 0.841 | 0.837 |
| Rings | 0.509 | 0.950 | 0.574 | 0.950 | 0.915 | 0.921 |
| XOR | 0.513 | 0.934 | 0.641 | 0.933 | 0.883 | 0.910 |

A linear boundary struggles to separate concentric rings. KNN and the RBF SVM can form curved boundaries and both achieved mean F1 of 0.950 in this setting. The app also includes Gaussian Naive Bayes and a majority-class baseline.

In regression, fitting a sine signal with 24 training points and noise standard deviation 0.2 gave these mean test RMSE values over five seeds:

| Method | Test RMSE |
|---|---:|
| Linear OLS | 0.706 |
| Degree-14 OLS | 870.610 |
| Validation-selected polynomial OLS | 0.375 |
| Degree-14 ridge with validation-selected penalty | 0.635 |

The degree-14 OLS average reflects extreme failures on small samples. Its median was 105.968 and the five runs ranged from 1.262 to 3042.151. At 240 training points, its mean test RMSE fell to 0.207. Explore individual runs in the included CSV files.

These are results for the supplied synthetic generators and parameter grids. They illustrate behavior under controlled conditions.

## Explore the app

### Classification

Choose linear, concentric-ring or XOR data. Change the training-set size, initial class balance and probability of flipping a label. The app displays decision regions for logistic regression, KNN, Gaussian Naive Bayes, a decision tree, a random forest, linear SVM, RBF SVM and a majority baseline.

Compare accuracy, balanced accuracy, precision, recall and F1 across seeds. Select a model to inspect its confusion matrix for the first seed.

### Regression

Fit a linear, cubic or sine signal with varying training-set sizes and noise. Compare polynomial OLS and ridge fits with the known noise-free signal. A degree sweep shows training, validation and test RMSE, while the table summarizes results across seeds.

## Getting started

Python 3.11 or 3.12 is recommended. From the project directory on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` before installing the requirements.

To regenerate the benchmark CSVs:

```bash
python benchmark.py
```

This overwrites the CSV files in `results/`. The app also provides CSV downloads for the settings currently displayed.

## Experiment design

Each model in a run receives the same training, validation and test data. Classification uses independent datasets for each split. Regression uses a random split with 120 validation and 400 test points. The bundled benchmarks use five seeds per condition.

Training means and standard deviations are used to scale features for logistic regression, KNN and both SVMs. KNN's neighbor count, the decision tree's depth and the SVM parameters are selected using validation F1. For regression, validation RMSE selects the polynomial degree and the ridge penalty. The test set provides a separate evaluation of the selected models.

The regression degree plot also displays test error at each degree to illustrate overfitting. Choosing a degree after inspecting that curve would use test information for model selection.

## Implementation

The project reuses and extends my homework implementations of logistic gradient descent, Gaussian Naive Bayes parameters, decision-tree splitting, forest bootstrap and voting, OLS, polynomial features and ridge regression. KNN voting and the Gini split were adapted for efficient comparisons. The Gaussian Naive Bayes prediction step was completed in log space.

The random forest uses scikit-learn decision trees as base learners. Linear and RBF SVMs use scikit-learn's SVC optimizer, with the RBF kernel computed from the homework formula.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit controls, plots and downloads |
| `classification.py` | Classification models and metrics |
| `regression.py` | Polynomial basis, OLS, ridge and related functions |
| `study.py` | Dataset generation, validation and evaluation |
| `benchmark.py` | Reproducible benchmark configurations |
| `results/` | Per-run CSVs and summary figure |
| `REPORT.md` | Detailed protocol, results and interpretation |

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from study import CLASSIFIERS, GEOMETRIES, REGRESSORS, SIGNALS, run_classification, run_regression

st.set_page_config(page_title="Supervised Learning Lab", layout="wide")
st.title("Supervised Learning Lab")

classification = st.sidebar.radio("Task", ("Classification", "Regression")) == "Classification"
with st.sidebar.form("classification" if classification else "regression"):
    if classification:
        geometry = st.selectbox("Class geometry", GEOMETRIES, index=1)
        size = st.select_slider("Training points", (80, 160, 320, 640), value=160)
        prevalence = st.slider("Class 1 share before label flips (%)", 5, 50, 50, 5) / 100
        flip_rate = st.slider("Random label flips (%)", 0, 30, 5, 5) / 100
    else:
        signal = st.selectbox("True signal", SIGNALS, index=2)
        size = st.select_slider("Training points", (24, 48, 120, 240), value=24)
        noise = st.slider("Noise standard deviation", 0., 1., .2, .05)
        max_degree = st.slider("High polynomial degree", 3, 18, 14)
    repeats = st.select_slider("Random seeds", (3, 5, 10), value=5)
    st.form_submit_button("Run experiment", type="primary")


@st.cache_data(max_entries=8, show_spinner="Fitting classifiers…")
def classification_results(geometry, size, prevalence, flip_rate, repeats):
    return run_classification(geometry, size, prevalence, flip_rate, repeats)


@st.cache_data(max_entries=8, show_spinner="Fitting regression models…")
def regression_results(signal, size, noise, max_degree, repeats):
    return run_regression(signal, size, noise, max_degree, repeats)


def show_figure(fig):
    st.pyplot(fig)
    plt.close(fig)


def show_summary(data, methods, columns):
    grouped = data.groupby("method")[list(columns)]
    mean_tab, sd_tab = st.tabs(["Mean across seeds", "Standard deviation across seeds"])
    for tab, summary in [(mean_tab, grouped.mean()), (sd_tab, grouped.std())]:
        tab.dataframe(summary.reindex(methods).rename(columns=columns).round(4))


if classification:
    st.header("Classification boundaries")
    data, (test, truth, edge, surfaces) = classification_results(
        geometry, size, prevalence, flip_rate, repeats)
    st.caption(f"{geometry} · {size} train / 200 validation / 400 test points per seed. "
               "Panels show seed 1. Background is the predicted class and dots are test labels.")
    fig, axes = plt.subplots(2, 4, figsize=(12, 6), layout="constrained", sharex=True, sharey=True)
    for ax, method in zip(axes.flat, CLASSIFIERS):
        ax.contourf(edge, edge, surfaces[method], levels=[-.5, .5, 1.5],
                    colors=["#d9e9f7", "#fae5d0"])
        for label, color, marker in ((0, "#235986", "o"), (1, "#9b4715", "^")):
            ax.scatter(*test[truth == label].T, color=color, marker=marker, s=10, alpha=.7)
        ax.set(xlim=(edge[0], edge[-1]), ylim=(edge[0], edge[-1]), title=method)
        ax.set_aspect("equal", adjustable="box")
    show_figure(fig)
    show_summary(data, CLASSIFIERS, dict(accuracy="Accuracy", balanced_accuracy="Balanced accuracy",
                                        precision="Class 1 precision", recall="Class 1 recall",
                                        f1="Class 1 F1"))
    method = st.selectbox("Inspect first-seed confusion matrix", CLASSIFIERS, index=CLASSIFIERS.index("RBF SVM"))
    row = data[(data.seed == 1) & (data.method == method)].iloc[0]
    fig, ax = plt.subplots(figsize=(3.5, 2.8), layout="constrained")
    counts = np.array([[row.tn, row.fp], [row.fn, row.tp]])
    ax.imshow(counts / np.maximum(counts.sum(axis=1, keepdims=True), 1),
              cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(counts.shape):
        ax.text(j, i, int(counts[i, j]), ha="center", va="center",
                color="white" if counts[i, j] > .6 * counts[i].sum() else "#192a32")
    ax.set(xlabel="Predicted class", ylabel="True class", xticks=[0, 1], yticks=[0, 1])
    st.caption(f"First-seed setting · {row.setting}")
    left, _ = st.columns([1, 2])
    with left:
        show_figure(fig)
    st.caption("KNN, the decision tree and both SVMs select hyperparameters on validation F1. "
               "Test scores use labels with the selected flip rate.")
else:
    st.header("Regression curves and overfitting")
    data, sweep, (x, y, grid, clean, curves) = regression_results(
        signal, size, noise, max_degree, repeats)
    st.caption(f"{signal} · {size} train / 120 validation / 400 test points per seed. "
               "The left panel shows the first seed. The right panel uses all seeds.")
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.scatter(x, y, s=15, color="#788594", label="Training points")
        ax.plot(grid, clean, "k:", lw=2, label="True signal")
        for method, fitted in curves.items():
            ax.plot(grid, fitted, lw=1.6, label=method)
        limit = max(1., np.max(np.abs(clean)), np.max(np.abs(y))) * 1.15
        ax.set(xlabel="x", ylabel="Response", ylim=(-limit, limit))
        ax.legend(fontsize=7)
        show_figure(fig)
        if any(np.max(np.abs(fitted)) > limit for fitted in curves.values()):
            st.caption("Some fitted values extend beyond the vertical axis.")
    with right:
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        averages = sweep.groupby("degree")[["train_rmse", "validation_rmse", "test_rmse"]].mean()
        for key, label in [("train_rmse", "Train"), ("validation_rmse", "Validation"),
                           ("test_rmse", "Test")]:
            ax.plot(averages.index, averages[key], ".-", label=label)
        ax.set(xlabel="OLS polynomial degree", ylabel="Mean RMSE", yscale="log")
        ax.legend(fontsize=8)
        show_figure(fig)
    show_summary(data, REGRESSORS, dict(test_rmse="Test RMSE", signal_rmse="True signal RMSE",
                                       r2="Test R²"))
    st.dataframe(data[data.seed == 1][["method", "degree", "penalty"]].rename(
        columns={"method": "First-seed model", "degree": "Degree", "penalty": "Ridge λ"}),
        hide_index=True)
    st.caption("Validation RMSE selects the degree and ridge penalty. Test RMSE includes new "
               "observation noise. True signal RMSE compares predictions with the noise-free function.")
    st.download_button("Download degree sweep (CSV)", sweep.to_csv(index=False),
                       "degree-sweep.csv", "text/csv")

st.download_button("Download model results (CSV)", data.to_csv(index=False),
                   "supervised-runs.csv", "text/csv")

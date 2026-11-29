"""Paired holdout experiments for classification and regression."""
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import classification as clf
import regression as reg

GEOMETRIES = ("Linear", "Rings", "XOR")
SIGNALS = ("Linear", "Cubic", "Sine")
CLASSIFIERS = ("Majority baseline", "Logistic regression", "KNN", "Gaussian Naive Bayes",
               "Decision tree", "Random forest", "Linear SVM", "RBF SVM")
REGRESSORS = ("Linear OLS", "High-degree OLS", "Validation-selected OLS", "High-degree ridge")


def make_classification(n, geometry, prevalence, flip_rate, seed):
    rng = np.random.default_rng(seed)
    positives = round(n * prevalence)
    labels = rng.permutation(np.repeat([0, 1], [n-positives, positives]))
    if geometry == "Rings":
        angle = rng.uniform(0, 2*np.pi, size=n)
        radius = .65 + .8 * labels + rng.normal(0, .12, size=n)
        X = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    elif geometry == "XOR":
        direction = rng.choice([-1, 1], size=n)
        X = np.column_stack((direction, direction * (1 - 2*labels)))
        X = X + rng.normal(0, .38, size=X.shape)
    else:
        X = rng.normal(0, .8, (n, 2))
        X[:, 0] += 2*labels - 1
        X[:, 1] += .5 * (2*labels - 1)
    y = labels ^ (rng.random(n) < flip_rate)
    return X, y


def intercept(X):
    return np.column_stack((np.ones(len(X)), X))


def classify_run(geometry, n_train, prevalence, flip_rate, seed):
    train, y_train = make_classification(n_train, geometry, prevalence, flip_rate, seed)
    val, y_val = make_classification(200, geometry, prevalence, flip_rate, seed+10_000)
    test, y_test = make_classification(400, geometry, prevalence, flip_rate, seed+20_000)

    edge = np.linspace(-2.7, 2.7, 101)
    xx, yy = np.meshgrid(edge, edge)
    grid = np.column_stack((xx.ravel(), yy.ravel()))
    query = np.vstack((val, test, grid))

    train_scaled, query_scaled, _, _ = clf.standardize_train_apply(train, query)
    predictions = {}

    def record(method, prediction, setting, oob=None):
        predictions[method] = (prediction[200:600], prediction[600:].reshape(xx.shape), setting, oob)

    def validation_score(pred):
        return clf.binary_metrics(y_val, pred[:200])["f1"]

    record("Majority baseline", np.full(len(query), int(y_train.mean() > .5)), "—")
    weights, _ = clf.logistic_gradient_descent(intercept(train_scaled), y_train)
    record("Logistic regression", (intercept(query_scaled) @ weights >= 0).astype(int), "—")
    k_values = (1, 5, 15, 31)
    nearest = {k: (p >= .5).astype(int)
               for k, p in clf.knn_scores(train_scaled, y_train, query_scaled, k_values).items()}
    best_k = max(k_values, key=lambda k: validation_score(nearest[k]))
    record("KNN", nearest[best_k], f"k = {best_k}")
    record("Gaussian Naive Bayes", clf.gaussian_nb_predict(train, y_train, query), "—")

    depths = (2, 4, 8)
    trees = {depth: clf.decision_tree_train_predict(train, y_train, query, max_depth=depth)[1]
             for depth in depths}
    best_depth = max(depths, key=lambda depth: validation_score(trees[depth]))
    record("Decision tree", trees[best_depth], f"depth cap = {best_depth}")
    forest = clf.forest_oob(train, y_train, query, n_estimators=30, max_depth=8, seed=seed)
    record("Random forest", forest["predictions"], "30 trees · depth cap 8", forest["oob_accuracy"])

    for method, kernel in (("Linear SVM", "linear"), ("RBF SVM", "rbf")):
        prediction, setting = clf.select_svm(train_scaled, y_train, query_scaled,
                                             len(y_val), kernel, validation_score)
        record(method, prediction, setting)

    rows, surfaces = [], {}
    for method, (pred, surface, setting, oob) in predictions.items():
        tn, fp, fn, tp = clf.confusion_matrix(y_test, pred, [0, 1]).ravel()
        metrics = clf.binary_metrics(y_test, pred)
        negative_recall = tn / (tn+fp) if tn+fp else np.nan
        balanced = .5 * (metrics["recall"] + negative_recall)
        rows.append(dict(geometry=geometry, n_train=n_train, prevalence=prevalence,
                         flip_rate=flip_rate, seed=seed, method=method, setting=setting,
                         balanced_accuracy=balanced, tn=tn, fp=fp, fn=fn, tp=tp,
                         oob_accuracy=oob, **metrics))
        surfaces[method] = surface
    return rows, (test, y_test, edge, surfaces)


def signal(x, kind):
    if kind == "Cubic":
        return .3 + 2*x - 2.6*x**3
    if kind == "Sine":
        return np.sin(2*np.pi*x)
    return .3 + 1.5*x


def regression_run(kind, n_train, noise, max_degree, seed):
    rng = np.random.default_rng(seed)
    sizes = (n_train, 120, 400)
    x = rng.uniform(-1., 1., sum(sizes))
    clean = signal(x, kind)
    y = clean + rng.normal(0., noise, len(x))
    # Exact split counts use random HW5 indices, with a rounding-safe fraction.
    train, val, test = reg.split_indices(len(x), (sizes[0]+.25)/len(x),
                                          (sizes[1]+.25)/len(x), seed+30_000)
    grid = np.linspace(-1, 1, 301)
    degrees = range(1, max_degree+1)
    degree_rows, coefficients = [], {}
    for degree in degrees:
        basis = reg.design_matrix(x, degree)
        w = reg.ols(basis[train], y[train])
        prediction = reg.predict(basis, w)
        degree_rows.append(dict(seed=seed, degree=degree, signal=kind, noise_sd=noise,
                                n_train=n_train, train_rmse=np.sqrt(reg.mse(y[train], prediction[train])),
                                validation_rmse=np.sqrt(reg.mse(y[val], prediction[val])),
                                test_rmse=np.sqrt(reg.mse(y[test], prediction[test]))))
        coefficients[degree] = w
    best_degree = min(degree_rows, key=lambda row: row["validation_rmse"])["degree"]
    basis = reg.design_matrix(x, max_degree)
    penalties = (1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1., 100.)
    weights = {lam: reg.ridge(basis[train], y[train], lam) for lam in penalties}
    best_lambda = min(penalties, key=lambda lam: reg.mse(y[val], reg.predict(basis[val], weights[lam])))
    fits = ((1, coefficients[1], 0.), (max_degree, coefficients[max_degree], 0.),
            (best_degree, coefficients[best_degree], 0.), (max_degree, weights[best_lambda], best_lambda))
    rows, curves = [], {}
    for method, (degree, w, lam) in zip(REGRESSORS, fits):
        prediction = reg.predict(reg.design_matrix(x[test], degree), w)
        test_mse = reg.mse(y[test], prediction)
        rows.append(dict(signal=kind, noise_sd=noise, max_degree=max_degree, n_train=n_train,
                         seed=seed, method=method, degree=degree, penalty=lam,
                         test_rmse=np.sqrt(test_mse), signal_rmse=np.sqrt(reg.mse(clean[test], prediction)),
                         r2=1 - test_mse / y[test].var()))
        curves[method] = reg.predict(reg.design_matrix(grid, degree), w)
    return rows, degree_rows, (x[train], y[train], grid, signal(grid, kind), curves)


def run_classification(geometry, n_train, prevalence, flip_rate, repetitions):
    rows, example = [], None
    with threadpool_limits(1):
        for seed in range(1, repetitions+1):
            result, plot = classify_run(geometry, n_train, prevalence, flip_rate, seed)
            rows.extend(result)
            if example is None:
                example = plot
    return pd.DataFrame(rows), example


def run_regression(kind, n_train, noise, max_degree, repetitions):
    rows, degree_rows, example = [], [], None
    with threadpool_limits(1):
        for seed in range(1, repetitions+1):
            result, sweep, plot = regression_run(kind, n_train, noise, max_degree, seed)
            rows.extend(result)
            degree_rows.extend(sweep)
            if example is None:
                example = plot
    return pd.DataFrame(rows), pd.DataFrame(degree_rows), example

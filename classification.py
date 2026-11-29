import numpy as np
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from scipy.spatial.distance import cdist

def confusion_matrix(y_true, y_pred, classes) -> np.ndarray:
    C = len(classes)
    matrix = np.zeros((C,C), dtype=int)
    N = len(y_pred)
    for i in range(N):
        a = y_true[i]
        b = y_pred[i]
        c_a = -1
        c_b = -1
        for j in range(C):
            if classes[j] == a:
                c_a = j
            if classes[j] == b:
                c_b = j
        matrix[c_a,c_b] += 1
    return matrix

def binary_metrics(y_true,y_pred) -> dict[str, float]:
    tp = 0
    fn = 0
    fp = 0
    tn = 0
    N = len(y_pred)
    for i in range(N):
        if y_pred[i] == 1 and y_true[i] == 1:
            tp += 1
        elif y_pred[i] != 1 and y_true[i] == 1:
            fn += 1
        elif y_pred[i] == 1 and y_true[i] != 1:
            fp += 1
        else:
            tn += 1
    accuracy = (tp+tn)/(tp+tn+fp+fn) if N > 0 else 0.0
    precision = tp/(tp+fp) if tp + fp else 0.0
    recall = tp/(tp+fn) if tp + fn else 0.0
    f1 = 2 *precision *recall / (precision + recall) if precision + recall else 0.0

    return {"accuracy":float(accuracy), "precision": float(precision), "recall":recall, "f1":float(f1)}

def standardize_train_apply(X_train,X_other) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(X_train,axis=0)
    std = np.std(X_train,axis=0)
    for i in range(len(std)):
        if std[i] == 0:
            std[i] = 1
    Xt = (X_train - mean)/std
    Xo = (X_other - mean)/std
    return Xt, Xo, mean, std

def gaussian_nb_parameters(X,y) -> dict[str, np.ndarray]:
    N = len(y)
    classes, counts = np.unique(y, return_counts=True)
    C = len(classes)
    d = X.shape[1]
    priors = counts/N
    means = []
    var = []
    for c in classes:
        classed = X[y == c]
        if len(classed) == 0:
            means.append([0 for _ in range(d)])
            continue
        mean = np.mean(classed,axis=0)
        var.append(np.var(classed,axis=0))
        means.append(mean)
    return {
        "classes": classes,
        "prior": priors,
        "mean": np.array(means),
        "var": np.array(np.maximum(var,1e-9))
    }

def stable_sigmoid(z) -> np.ndarray:
    if type(z) is float:
        ans = 0
        if z>=0:
            ans = 1 / (1 + np.exp(-z))
        else:
            ans = np.exp(z)/ (1+np.exp(z))
        return ans
    scores  = np.zeros(z.shape,dtype=float)
    positive = z >= 0
    out = 1/ (1 + np.exp(-z[positive]))
    scores[positive] = out
    expzn = np.exp(z[~positive])
    scores[~positive] = expzn / (1 + expzn)
    return scores

def loss(z,y):
    return np.mean(np.logaddexp(0,z) - y*z)

def gradient(X,z,y):
    p = stable_sigmoid(z)
    return (X.T@(p-y))/len(X)

def logistic_gradient_descent(X,y,learning_rate=0.1,max_steps=500,tol=1e-6) -> tuple[np.ndarray, np.ndarray]:
    """Task 23 (required): batch gradient descent on mean binary cross-entropy."""
    N,d = X.shape
    loss_history = []
    w = np.zeros(d,dtype=float)
    z = X@w
    loss_history.append(loss(z,y))
    for i in range(max_steps):
        g = gradient(X,z,y)
        if np.linalg.norm(g) <= tol:
            break
        w = w - learning_rate * g
        z = X@w
        loss_history.append(loss(z,y))
    return w, np.array(loss_history, dtype=float)

def decision_tree_train_predict(X_train,y_train,X_query,max_depth=4,min_samples_split=2) -> tuple[dict[str, object], np.ndarray]:
    def grow(x,y,depth):
        classes, counts = np.unique(y, return_counts=True)
        node = {"prediction":classes[np.argmax(counts)]}
        if len(y) < min_samples_split or len(counts) == 1 or depth >= max_depth: return node
        feature, threshold, gain = best_gini_split(x,y)
        if feature is None:
            return node
        mask = x[:,feature] <= threshold
        left = x[mask]
        right = x[~mask]
        node["feature"] = int(feature) 
        node["threshold"] = float(threshold)
        node["left"] = grow(left,y[mask], depth+1)
        node["right"] = grow(right, y[~mask], depth+1)
        return node
    def predict(x,node):
        while "feature" in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["prediction"]
    tree = grow(X_train,y_train,0)
    pred = np.array([predict(c,tree) for c in X_query], dtype=int)
    return tree, pred

def bootstrap_oob(n_samples,seed=42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed=seed)
    bootstrap = rng.integers(0,n_samples,n_samples)
    oob = list(range(n_samples))
    for item in bootstrap:
        if item in oob:
            oob.remove(item)
    return bootstrap, np.array(oob)

def majority_vote(predictions, classes) -> np.ndarray:
    M = predictions.shape[1]
    result = np.zeros(M, dtype=int)
    # Iterate over each query column
    for j in range(M):
        # vals is automatically sorted ascending
        vals, counts = np.unique(predictions[:, j], return_counts=True)
        # argmax returns the first index of the max, naturally breaking ties to the smallest val
        result[j] = vals[np.argmax(counts)]
        
    return result

def forest_oob(X,y,X_query,n_estimators=30,max_depth=None,max_features=None,seed=42) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    N,d = X.shape
    m = X_query.shape[0]
    classes = np.unique(y)
    C = len(classes)
    oob_votes = np.zeros((N,C), dtype=int)
    predictions = []
    if max_features is None:
        max_features = max(1, int(d**0.5))

    for _ in range(n_estimators):
        boot_seed = rng.integers(0,2**31-1)
        tree_seed = rng.integers(0,2**31-1)
        bootstrap , oob = bootstrap_oob(N,boot_seed)
        tree = DecisionTreeClassifier(max_depth=max_depth, 
                                      max_features=max_features,
                                        random_state=tree_seed).fit(X[bootstrap], y[bootstrap])
        predictions.append(tree.predict(X_query))
        if len(oob):
            oob_pred = tree.predict(X[oob])
            for k in range(C):
                oob_votes[oob,k] += oob_pred == classes[k]

    oob_counts = np.sum(oob_votes, axis=1)
    covered = oob_counts > 0
    predict = np.full(N,-1,dtype=int)
    if covered.any():
        predict[covered] = classes[np.argmax(oob_votes[covered], axis=1)]
        acc = float(np.mean(predict[covered] == y[covered]))
    else:
        acc = float("nan")
    return {
        "predictions": majority_vote(np.array(predictions), classes),
        "oob_predictions": predict,
        "oob_counts": oob_counts,
        "oob_accuracy": acc,
        "oob_coverage": float(covered.mean()),
    }

def best_gini_split(X, y):
    n, d = X.shape
    _, y = np.unique(y, return_inverse=True)
    indicators = np.eye(y.max() + 1, dtype=int)[y]
    totals = indicators.sum(axis=0)
    parent_gini = 1 - np.sum((totals / n)**2)
    sizes = np.arange(1, n)
    feature, threshold, gain = None, None, 0.
    for column in range(d):
        order = np.argsort(X[:, column], kind="stable")
        values = X[order, column]
        left = np.cumsum(indicators[order], axis=0)[:-1]
        right = totals - left
        weighted_gini = 1 - (
            (left**2).sum(axis=1) / sizes
            + (right**2).sum(axis=1) / (n - sizes)
        ) / n
        gains = np.where(values[1:] > values[:-1], parent_gini - weighted_gini, -np.inf)
        i = gains.argmax()
        if gains[i] > gain + 1e-12:
            feature, threshold, gain = column, (values[i] + values[i+1]) / 2, gains[i]
    return feature, threshold, gain


def knn_scores(X_train, y_train, X_query, values):
    order = np.argsort(cdist(X_query, X_train, "sqeuclidean"), axis=1, kind="stable")
    positive_votes = np.cumsum(y_train[order[:, :max(values)]], axis=1)
    return {k: positive_votes[:, k - 1] / k for k in values}

def gaussian_nb_predict(X_train, y_train, X_query):
    parameters = gaussian_nb_parameters(X_train, y_train)
    centered = X_query[:, None, :] - parameters["mean"][None, :, :]
    variance = parameters["var"]
    likelihood = -.5 * (np.log(2 * np.pi * variance) + centered**2 / variance)
    scores = likelihood.sum(axis=2) + np.log(parameters["prior"])
    return parameters["classes"][scores.argmax(axis=1)]

def rbf_kernel(X, Z, gamma):
    return np.exp(-gamma * cdist(X, Z, "sqeuclidean"))

def select_svm(X, y, query, n_validation, kernel, score):
    if np.all(y == y[0]):
        return np.full(len(query), y[0]), "Single-class training set"

    best = None
    for gamma in ((.25, 1., 4.) if kernel == "rbf" else (None,)):
        if gamma is None:
            training, validation = X, query[:n_validation]
        else:
            training = rbf_kernel(X, X, gamma)
            validation = rbf_kernel(query[:n_validation], X, gamma)
        for penalty in (.1, 1., 10.):
            model = SVC(C=penalty, kernel="linear" if gamma is None else "precomputed")
            model.fit(training, y)
            validation_score = score(model.predict(validation))
            if best is None or validation_score > best[0]:
                best = validation_score, model, penalty, gamma

    _, model, penalty, gamma = best
    setting = f"C = {penalty:g}"
    if gamma is not None:
        query = rbf_kernel(query, X, gamma)
        setting += f" · γ = {gamma:g}"
    return model.predict(query), setting

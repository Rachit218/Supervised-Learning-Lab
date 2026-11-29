import numpy as np

def design_matrix(X: np.ndarray, degree: int) -> np.ndarray:
    a = [X**j for j in range(degree+1)]
    a = np.array(a)
    return a.T

def predict(Phi: np.ndarray, w: np.ndarray) -> np.ndarray:
    return Phi@w

def mse(y: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sum((y-y_pred)**2)/ len(y))

def ols(Phi: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(Phi,y,rcond=None)[0]

def ridge(Phi: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    r = np.eye(Phi.shape[1])
    r[0][0] = 0
    return np.linalg.lstsq(Phi.T@Phi+lam * r,Phi.T@y,rcond=None)[0]

def split_indices(n: int, train_fraction: float, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed=seed)
    perm = rng.permutation(n)
    return perm[:int(n*train_fraction)], perm[int(n*train_fraction):int(n*train_fraction)+int(n*val_fraction)], perm[int(n*train_fraction)+int(n*val_fraction):]
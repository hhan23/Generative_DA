import torch
import numpy as np
from typing import Optional, Sequence
from sklearn.model_selection import KFold  # sklearn only for KFold splitting
from time_series_model.forecast import forecast


def _symmetrize(A: torch.Tensor) -> torch.Tensor:
    return 0.5 * (A + A.T)

def sample_covariance(X: torch.Tensor) -> torch.Tensor:
    # X: (N, p)
    N, p = X.shape
    if N <= 1:
        raise ValueError("Need at least 2 samples to compute covariance")
    mean = X.mean(dim=0, keepdim=True)
    A = X - mean
    S = (A.T @ A) / (N - 1)
    return _symmetrize(S)

def _neg_log_likelihood(X_hold: torch.Tensor, mean_in: torch.Tensor, Sigma: torch.Tensor) -> float:
    # X_hold: (n_hold, p), mean_in: (p,) , Sigma: (p,p)
    # returns sum of negative log-likelihoods (float)
    p = Sigma.shape[0]
    # ensure symmetry
    Sigma = _symmetrize(Sigma)
    # add small jitter to Sigma for inversion safety (caller should add eps)
    try:
        L = torch.linalg.cholesky(Sigma)
    except RuntimeError:
        # if not PD, add jitter (shouldn't usually happen if caller added eps)
        jitter = 1e-6
        Sigma = Sigma + jitter * torch.eye(p, device=Sigma.device)
        L = torch.linalg.cholesky(Sigma)
    # compute logdet from cholesky: logdet = 2 * sum(log(diag(L)))
    logdet = 2.0 * torch.log(torch.diagonal(L)).sum()
    # solve for Mahalanobis efficiently using cho_solve
    # PyTorch doesn't have cho_solve directly, but we can solve L @ y = b then L.T @ x = y
    diff = X_hold - mean_in.view(1, -1)  # (n_hold, p)
    # Solve L @ z = diff.T  => z = L^{-1} diff.T
    z = torch.triangular_solve(diff.T, L, upper=False)[0]
    mahal = (z * z).sum(dim=0).sum()  # sum over elements -> sum of squared norms
    # n_hold * p * log(2pi) /2 term is constant across alpha; we can include for completeness
    n_hold = X_hold.shape[0]
    neglog = 0.5 * (n_hold * p * np.log(2 * np.pi) + n_hold * logdet + mahal)
    return float(neglog)

def estimate_shrinkage_covariance_cv(
    X: torch.Tensor,
    *,
    target: str = "diag",
    n_splits: int = 5,
    alphas: Optional[Sequence[float]] = None,
    eps: float = 1e-8,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Estimate covariance by shrinkage to a target (diag by default) with alpha chosen by K-fold CV.
    X: (N, p) samples (torch tensor)
    target: "diag" or "identity" or "scalar"
    n_splits: number of folds in CV
    alphas: iterable of candidate alphas in [0,1]; if None uses np.linspace(0,1,21)
    eps: final regularization added to diagonal (to ensure PD)
    returns: covariance matrix (p,p) on same device as X
    """
    if device is None:
        device = X.device
    X = X.to(device)
    N, p = X.shape
    if alphas is None:
        alphas = np.linspace(0.0, 1.0, 21)

    S_full = sample_covariance(X)  # full-sample S (may be used to build target)
    # build target T
    if target == "diag":
        T = torch.diag(torch.diag(S_full)).to(device)
    elif target == "identity":
        T = torch.eye(p, device=device)
    elif target == "scalar":
        mu = torch.trace(S_full) / p
        T = mu * torch.eye(p, device=device)
    else:
        raise ValueError("Unknown target")

    # KFold splitting (use sklearn KFold for convenience)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=0)
    alpha_scores = np.zeros(len(alphas), dtype=float)

    X_np = X.cpu().numpy()  # for splitting indices compatibility
    for fold_idx, (train_idx, hold_idx) in enumerate(kf.split(X_np)):
        X_train = torch.tensor(X_np[train_idx], dtype=X.dtype, device=device)
        X_hold = torch.tensor(X_np[hold_idx], dtype=X.dtype, device=device)

        # compute mean on train and sample cov on train
        mean_train = X_train.mean(dim=0)
        S_train = sample_covariance(X_train)

        # build T_train: use diagonals of S_train (keeps fold-specific target)
        if target == "diag":
            T_train = torch.diag(torch.diag(S_train))
        elif target == "identity":
            T_train = torch.eye(p, device=device)
        elif target == "scalar":
            mu_train = torch.trace(S_train) / p
            T_train = mu_train * torch.eye(p, device=device)

        # evaluate each alpha: compute Sigma_alpha on train, score neg log-likelihood on hold set
        for j, alpha in enumerate(alphas):
            Sigma_alpha = (1.0 - alpha) * S_train + alpha * T_train
            # ensure symmetry and add small eps for numerical stability
            Sigma_alpha = _symmetrize(Sigma_alpha) + eps * torch.eye(p, device=device)
            score = _neg_log_likelihood(X_hold, mean_train, Sigma_alpha)
            alpha_scores[j] += score

    # choose alpha minimizing CV score
    best_idx = int(np.argmin(alpha_scores))
    best_alpha = float(alphas[best_idx])

    # construct final estimator on full data
    S = S_full
    if target == "diag":
        T_full = torch.diag(torch.diag(S))
    elif target == "identity":
        T_full = torch.eye(p, device=device)
    else:
        mu_full = torch.trace(S) / p
        T_full = mu_full * torch.eye(p, device=device)

    Sigma_hat = (1.0 - best_alpha) * S + best_alpha * T_full
    Sigma_hat = _symmetrize(Sigma_hat) + eps * torch.eye(p, device=device)
    return Sigma_hat



def estimate_R_from_data(
    observations: torch.Tensor, 
    ground_truth: torch.Tensor, 
    diagonal_only: bool = True
) -> torch.Tensor:
    '''
    observation: [T, p]
    ground_truth: [T, p]
    '''
    T, p = observations.shape
    errors = observations - ground_truth  # Shape: [T, p]

    # 
    bias = torch.mean(errors, dim=0)
    print(f"观测误差平均偏差 (Bias): {bias.abs().mean().item():.4f}")

    # compute cov
    errors_centered = errors - bias
    R = (errors_centered.T @ errors_centered) / (T - 1)

    if diagonal_only:
        R = torch.diag(torch.diag(R))

    return R

def estimate_B_from_data(args, true_df, shrinkage_func, device='cuda'):
    
    seq_len = args.seq_len
    
    # 假设第0列是时间戳，从第1列开始是状态变量
    # 我们只关心状态变量的误差
    state_columns = true_df.columns[1:] 
    
    error_samples = []
    
    # 我们需要 seq_len 长度的历史来预测下一步
    # 因此遍历范围是从 0 到 len - seq_len
    num_samples = len(true_df) - seq_len
    for i in range(num_samples):
        # prepare input
        input_window = true_df.iloc[i : i + seq_len].to_numpy()
        # forecast
        pred = forecast(args, input_window)
        pred_flat = pred.flatten() # 展平，确保是一维向量
        # ground truth
        target_row = true_df.iloc[i + seq_len]
        target_state = target_row.iloc[1:].to_numpy(dtype=float)
        # error
        error = pred_flat - target_state
        error_samples.append(error)
    
    errors_tensor = torch.tensor(np.array(error_samples), dtype=torch.float32).to(device)
    bias = torch.mean(errors_tensor, dim=0)
    print(f"模型平均偏差 (L2 Norm): {torch.norm(bias):.4f}")
    errors_centered = errors_tensor - bias

    B = shrinkage_func(
        errors_centered,
        target="diag",   # 假设背景误差主要在对角线上，收缩更稳健
        n_splits=5,
        device=device
    )

    return B
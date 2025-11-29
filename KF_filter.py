import torch
from typing import Callable, Optional, Tuple
class EnsembleKalmanFilter:
  def __init__(
      self,
      R: torch.Tensor,
      ensemble_size: int,
      state_dim: int,
      inflation_factor: float = 1.05,
      localization_radius: Optional[float] = None,
      device: str = "cuda"
  ):
    self.N = ensemble_size
    self.p = state_dim
    self.inflation = inflation_factor
    self.loc_radius = localization_radius
    self.device = torch.device(device)
    self.R = R.to(self.device)
    self.ensemble = torch.zeros((self.N, self.p), device=self.device)
    self.observations = None 

  def initialize_ensemble(self, mean: torch.Tensor, std: torch.Tensor) -> None:
    mean = mean.to(self.device)
    std = std.to(self.device)
    perturbations = torch.randn(self.N, self.p, device=self.device) * std
    self.ensemble = mean + perturbations

  def forecast_step(self, model: Callable[[torch.Tensor], torch.Tensor]) -> None:
    for i in range(self.N):
      self.ensemble[i] = model(self.ensemble[i])

  def analysis_step(
      self,
      observations: torch.Tensor,
  ) -> torch.Tensor:
    y = observations.to(self.device)
    # Inflation
    ensemble_mean = torch.mean(self.ensemble, dim=0)
    self.ensemble = ensemble_mean + self.inflation * (self.ensemble - ensemble_mean)
    # peryturbed observation
    jitter = 1e-6 * torch.eye(self.p, device=self.device)
    try:
      L = torch.linalg.cholesky(self.R + jitter)
    except RuntimeError:
      L = torch.diag(torch.sqrt(torch.diag(self.R)))
    obs_noise = torch.randn(self.N, self.p, device=self.device) @ L.T
    # Y_perturbed
    Y_perturbed = y.unsqueeze(0).expand(self.N, self.p) + obs_noise

    X_mean = torch.mean(self.ensemble, dim=0)
    X_prime = self.ensemble - X_mean

    P = (X_prime.T @ X_prime) / (self.N - 1)
    # 
    S = P + self.R
    K = torch.linalg.solve(S + jitter, P).T # [p, p]
    # update 
    D = Y_perturbed - self.ensemble
    self.ensemble = self.ensemble + (D @ K.T)

    return torch.mean(self.ensemble, dim=0)
import torch
import yaml
import numpy as np
import csv
import pandas as pd
from typing import Callable, Tuple, Any
import os

from time_series_model.forecast import forecast
from KF_filter import EnsembleKalmanFilter
from varational import ThreeDVar
from est_covariance import estimate_shrinkage_covariance_cv, estimate_R_from_data, estimate_B_from_data


def auto_da(
    da_args, 
    pred_args, 
    input_init: pd.DataFrame, 
    timestamp: pd.DataFrame,
    forecast_fn: Callable,
    obs_seq: np.ndarray, 
    B_cov: torch.Tensor, 
    R_cov: torch.Tensor,
    device: str = "cuda"
) -> pd.DataFrame:
    # 1. basic parameter
    seq_len = pred_args.seq_len
    total_steps = len(obs_seq)
    da_interval = da_args.DA_timestep_interval
    state_dim = obs_seq.shape[1]

    if da_args.model.lower() == "enkf":
        num_particles = da_args.ensemble_size
    else:
        num_particles = 1

    print(f"--- Auto-DA Start ---")
    print(f"Model: {da_args.model}, Internal Particles (Batch): {num_particles}")
    print(f"Steps: {total_steps}, Interval: {da_interval}")
    
    # 2. device setting
    R_cov = R_cov.to(device)
    if B_cov is not None:
       B_cov = B_cov.to(device)
    
    # divide to time features
    history_time_axis = np.concatenate([input_init.iloc[:, 0].values, timestamp])
    # (seq_len, dim)
    init_data_np = input_init.iloc[:, 1:].values.astype(np.float32)
    # (1, seq_len, dim) -> (N, seq_len, dim)
    history_tensor = torch.tensor(init_data_np, device=device).unsqueeze(0)
    history_tensor = history_tensor.repeat(num_particles, 1, 1)
    saved_results = []

    # 3. init DA
    da_system = None
    if da_args.model.lower() == "enkf":
       da_system = EnsembleKalmanFilter(
          R=R_cov,
          ensemble_size=da_args.ensemble_size,
          state_dim=state_dim,
          inflation_factor=getattr(da_args, 'inflation', 1.05),
          device=device
       )
       # initial ensemble and std
       init_mean = history_tensor[0, -1, :]
       init_std = torch.sqrt(torch.diag(R_cov))
       da_system.initialize_ensemble(init_mean, init_std)
       # ensemble = mean + perturbations
       history_tensor[:, -1, :] = da_system.ensemble

    elif da_args.model.lower() == "3dvar":
       da_system = ThreeDVar(
          background_covariance=B_cov,
          R=R_cov,
          state_dim=state_dim,
          device=device
       )
       da_system.state = history_tensor[0, -1, :]

    for t in range(total_steps):
        # step 1: forecast
        input_window = history_tensor[:, -seq_len:, :]
        input_window_np_val = input_window.cpu().numpy()
        current_window_times = history_time_axis[t : t + seq_len]
        # (N, seq)
        batch_times = np.tile(current_window_times, (num_particles, 1))
        # (N, seq, 1)
        batch_times = batch_times[:, :, np.newaxis]
        # concatenate time stamp
        input_window_with_time = np.concatenate([batch_times, input_window_np_val], axis=2)

        pred_state_np = forecast_fn(pred_args, input_window_with_time)
        pred_state_tensor = torch.tensor(pred_state_np.squeeze(1), dtype=torch.float32, device=device)

        current_time = timestamp[t]

        final_state_tensor = pred_state_tensor.clone()

        # step 2: assimilation
        is_da_step = ((t + 1) % da_interval == 0)
        if is_da_step:
          obs_t = torch.tensor(obs_seq[t], dtype=torch.float32, device=device)

          if da_args.model.lower() == "3dvar":         
              # 1. 设置背景场
              da_system.state = pred_state_tensor[0]
              # 2. 分析步骤
              analysis = da_system.analysis_step(obs_t, mode='analytic')
              # 3. 更新结果
              final_state_tensor[0] = analysis
          elif da_args.model.lower() == "enkf":
              # 1. 将预测结果赋值给 EnKF 的 ensemble
              da_system.ensemble = pred_state_tensor
              # 2. 分析步骤 (更新 ensemble)
              da_system.analysis_step(obs_t)
              # 3. 获取更新后的结果
              final_state_tensor = da_system.ensemble

        # step 3: update history
        new_step = final_state_tensor.unsqueeze(1)
        history_tensor = torch.cat([history_tensor, new_step], dim=1)

        step_mean = torch.mean(final_state_tensor, dim=0)
        result_row = [current_time] + step_mean.cpu().tolist()
        saved_results.append(result_row)
    # output
    columns = input_init.columns
    result_df = pd.DataFrame(saved_results, columns=columns)
    final_df = pd.concat([input_init, result_df], axis=0, ignore_index=True)

    return final_df


class Config:
    def __init__(self, config_path):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

    def __getattr__(self, item):
        return self.config.get(item)

if __name__ == '__main__':
  # 1. loading config
  da_config = Config('da_config.yaml')
  pred_config = Config('time_series_model/config.yaml')
  device = torch.device("cuda" if (da_config.cuda and torch.cuda.is_available()) else "cpu")
  print(f"Running on {device}")

  # 2. loading data
  condition = da_config.condition
  true_path = f'data/{condition}.csv'
  obs_path = f'data/obs_{condition}.csv'
  pred_path = f'data/pred_{condition}.csv'
  # input init
  df_true = pd.read_csv(true_path)
  df_obs = pd.read_csv(obs_path)
  df_pred = pd.read_csv(pred_path)

  x_true = df_true.iloc[:, 1:].values.astype(np.float32)
  y_obs = df_obs.iloc[:, 1:].values.astype(np.float32)
  x_model = df_pred.iloc[:, 1:].values.astype(np.float32)
  
  timestamps = df_true.iloc[:, 0].values

  # 3. compute cov B and R
  print("Computing Covariance Matrices...")
  # R
  obs_residuals = torch.tensor(y_obs - x_true, device=device)
  obs_residuals = obs_residuals - obs_residuals.mean(dim=0)
  R_cov = estimate_shrinkage_covariance_cv(obs_residuals, target="diag", device=device)
  R_cov_cpu = R_cov.cpu().numpy()
  np.save(f'./data/R_cov_{condition}.npy', R_cov_cpu)
  print(f"R Matrix Shape: {R_cov.shape}")  # B
  # B
  B_cov = None
  b_cov_path = f'./data/B_cov_{condition}.npy'
  if da_config.model.lower() == "3dvar":
    if os.path.exists(b_cov_path):
      print(f">>> Found existing B matrix at {b_cov_path}, loading...")
      B_cov_cpu = np.load(b_cov_path)
      B_cov = torch.from_numpy(B_cov_cpu).float().to(device)
    else:
      print(">>> B matrix file not found, calculating...")
      bg_residuals = torch.tensor(x_model - x_true, device=device)
      bg_residuals = bg_residuals - bg_residuals.mean(dim=0)
      B_cov = estimate_B_from_data(pred_config, df_true, estimate_shrinkage_covariance_cv, device)
      B_cov_cpu =  B_cov.cpu().numpy()
      np.save(f'./data/B_cov_{condition}.npy', B_cov_cpu)
    print(f"B Matrix Shape: {B_cov.shape}")

  # 4. prepare data
  seq_len = pred_config.seq_len
  input_init_df = df_true.iloc[:seq_len]
  # obs seq
  obs_seq_np = df_obs.iloc[seq_len:, 1:].values
  # timestamp seq
  future_timestamps = df_true.iloc[seq_len:, 0].values

  # 5. run auto da
  print(f">>> Running Auto-DA ({da_config.model})...")
  da_result_df = auto_da(da_config, pred_config, input_init_df, future_timestamps,
                         forecast, obs_seq_np, B_cov, R_cov, device)
  
  # 6. save
  save_path = f'data/da_{da_config.model}_{da_config.ensemble_size}_{da_config.DA_timestep_interval}_{condition}.csv'
  da_result_df.to_csv(save_path, index=False)
  print(f"Results saved to: {save_path}")


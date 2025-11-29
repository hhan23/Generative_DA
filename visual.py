
import matplotlib.pyplot as plt 
import numpy as np
from typing import Callable
import pandas as pd
import os

from time_series_model.decode import decoder
from autogression import Config

def visual(pred, true, out_path, i):
  diff = pred - true

  combined_min = np.nanmin([true, pred])
  combined_max = np.nanmax([true, pred])
  fig, axes = plt.subplots(1, 3, figsize=(12, 4))
  im0 = axes[0].imshow(true, vmin=combined_min, vmax=combined_max, aspect='auto')
  axes[0].set_title('True')
  axes[0].axis('off')
  im1 = axes[1].imshow(pred, vmin=combined_min, vmax=combined_max, aspect='auto')
  axes[1].set_title('Pred')
  axes[1].axis('off')
  diff_abs_max = np.nanmax(np.abs(diff))
  if diff_abs_max == 0 or np.isnan(diff_abs_max):
    diff_vmax = 1.0
  else:
    diff_vmax = diff_abs_max
  im2 = axes[2].imshow(diff, vmin=-diff_vmax, vmax=diff_vmax, aspect='auto', cmap='bwr')
  axes[2].set_title('Pred - True')
  axes[2].axis('off')

  # colorbars（放在每个子图下面）
  fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
  fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
  fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

  out_path = os.path.join(out_path, f'{i}.png')
  plt.tight_layout()
  plt.savefig(out_path, dpi=200)
  plt.close(fig)

if __name__ == '__main__':
  pred_config = Config('time_series_model/config.yaml')
  da_config = Config('da_config.yaml')
  condition = da_config.condition
  #data_path = f'data/pred_{condition}.csv'
  data_path = f'data/da_result_{da_config.ensemble_size}_{da_config.DA_timestep_interval}_{condition}.csv'
  true_path = f'data/{condition}.csv'

  #save_path = f'results/autogression_{condition}'
  save_path = f'results/{da_config.model}_{da_config.ensemble_size}_{da_config.DA_timestep_interval}_{condition}'
  os.makedirs(save_path, exist_ok=True)
  
  pred_data = pd.read_csv(data_path).values[:,1:].astype(float)
  true_data = pd.read_csv(true_path).values[:,1:].astype(float)
  iter = 100
  for i in range(iter):
    pred = pred_data[i,:].reshape(1, -1)
    true = true_data[i,:].reshape(1, -1)
    pred_result = decoder(pred_config, pred)
    true_result = decoder(pred_config, true)
    visual(pred_result, true_result, save_path, i)


import numpy as np
import yaml
import pandas as pd

from time_series_model.forecast import forecast

# auto predict from 0 to max time
# input: [[time_stamp1, latent vector1, vector2, ...], [stamp2, vector1, ...], ...] shape: seq_len, d+1
def autogressive_pred(args, input_init, stamp):
  iter = 800 - args.seq_len
  input = input_init
  all_pred = input
  for i in range(iter):
    # forecast
    pred = forecast(args, input)
    time_stamp = stamp[args.seq_len+i]
    preds_with_time = np.concatenate([[time_stamp], pred.flatten()])
    pred_df = pd.DataFrame([preds_with_time], columns=header)
    # save pred
    all_pred = pd.concat([all_pred, pred_df], ignore_index=True)
    # updata input
    input = all_pred.iloc[-args.seq_len:, :].to_numpy()
  # output all results
  return all_pred

class Config:
  def __init__(self, config_path):
    with open(config_path, 'r') as file:
      self.config = yaml.safe_load(file)

  def __getattr__(self, item):
    return self.config.get(item)

if __name__ == '__main__':
  da_config = Config('da_config.yaml')
  pred_config = Config('time_series_model/config.yaml')
  condition = da_config.condition
  true_path = f'data/{condition}.csv'
  df = pd.read_csv(true_path)
  header = df.columns.tolist()
  input_init = df.iloc[:pred_config.seq_len]
  time_stamp = df.iloc[:,0]
  pred_result = autogressive_pred(pred_config, input_init, time_stamp)
  pred_path = f'data/pred_{condition}.csv'
  pred_df = pd.DataFrame(pred_result, columns=header)
  pred_df.to_csv(pred_path, index=False)
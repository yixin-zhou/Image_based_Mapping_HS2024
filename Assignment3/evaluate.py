from util.eval import model_eval
from util.tools import load_params
import h5py
import os
import numpy as np
from tqdm import tqdm

config = load_params()
month_list = config['month_list']
eval_area = config['eval_area']
model_name = config['model_name']
project_name = config['project_name']
results_path = os.path.join('results', model_name, project_name, f'{project_name}_predicted_DW.h5')

all_y_pred = []
all_y_true = []

with h5py.File(results_path, 'r') as predicted_dw, h5py.File('data/test_valid_mask.h5', 'r') as valid, h5py.File('data/test_CLOUD.h5') as cloud_mask, h5py.File('data/test_DW.h5') as true_dw:
    for month in tqdm(month_list, desc='extracting the labels monthly'):

        # Load ground truth DW and predicted DW
        y_pred = predicted_dw[month][...]
        y_true = true_dw[month][...]
        valid_mask = valid['valid_mask'][...]

        # Select the valid evaluation area
        if eval_area == 'cloud':
            valid_area = (cloud_mask == 1 | cloud_mask ==2)
        elif eval_area == 'background':
            valid_area = (cloud_mask == 0)
        elif eval_area == 'all':
            valid_area = valid_mask.copy()
        else:
            raise ValueError(f'The eval_area should either be cloud, background or all')
        non_nodata_mask = (y_pred != 9)
        valid_area = valid_area & valid_mask & non_nodata_mask

        # Calcuate the ground truth DW and predicted DW within valid area
        valid_y_pred = y_pred[valid_area].flatten()
        valid_y_true = y_true[valid_area].flatten()

        all_y_pred.append(valid_y_pred)
        all_y_true.append(valid_y_true)

all_y_pred = np.concatenate(all_y_pred)
all_y_true = np.concatenate(all_y_true)

metrics_savepath = os.path.join('results', model_name, project_name, f'metrics')
os.makedirs(metrics_savepath, exist_ok=True)

model_eval(y_true=all_y_true, y_pred=all_y_pred, filepath=os.path.join(metrics_savepath, f'{eval_area}_metrics.txt'))


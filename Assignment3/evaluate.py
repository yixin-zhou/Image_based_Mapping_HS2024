from util.eval import calculate_metrics_from_conf_matrix
from util.tools import load_params
from util.dw_type import DynamicWorldLabels
import h5py
import torch
import os
import numpy as np
from tqdm import tqdm
from torchmetrics.classification import ConfusionMatrix
import logging


config = load_params()
month_list = config['month_list']
eval_area = config['eval_area']
model_name = config['model_name']
project_name = config['project_name']
num_classes = len(DynamicWorldLabels)
device = config['device']
device = torch.device(device)
results_path = os.path.join('results', model_name, project_name, f'{project_name}_predicted_DW.h5')

confusion_matrices = []

with h5py.File(results_path, 'r') as predicted_dw, h5py.File('data/test_valid_mask.h5', 'r') as valid, h5py.File('data/test_CLOUD.h5') as cloud_mask, h5py.File('data/test_DW.h5') as true_dw:
    for month in tqdm(month_list, desc='Calculating the labels monthly'):

        # Load ground truth DW and predicted DW
        y_pred = predicted_dw[month][...]
        y_true = true_dw[month][...]
        valid_mask = valid['valid_mask'][...]
        cloud_data = cloud_mask[month][...]

        # Select the valid evaluation area
        if eval_area == 'cloud':
            valid_area = ((cloud_data == 1) | (cloud_data == 2))
        elif eval_area == 'background':
            valid_area = (cloud_data == 0)
        elif eval_area == 'all':
            valid_area = valid_mask.copy()
        else:
            raise ValueError(f'The eval_area should either be cloud, background or all')
        non_nodata_mask = (y_true != 9)
        valid_area = np.squeeze(valid_area) & valid_mask & np.squeeze(non_nodata_mask)

        # Calcuate the ground truth DW and predicted DW within valid area
        valid_y_pred = torch.from_numpy(y_pred[valid_area]).to(device)
        valid_y_true = torch.from_numpy(y_true[valid_area]).to(device).squeeze()

        assert torch.all((valid_y_pred >= 0) & (valid_y_pred < num_classes)), f"y_pred contains invalid values: {valid_y_pred.unique()}"
        assert torch.all((valid_y_true >= 0) & (valid_y_true < num_classes)), f"y_true contains invalid values: {valid_y_true.unique()}"

        conf_matrix_metric = ConfusionMatrix(task="multiclass", num_classes=num_classes).to(device)

        conf_matrix = conf_matrix_metric(valid_y_pred, valid_y_true)
        confusion_matrices.append(conf_matrix)


summed_conf_matrix = torch.stack(confusion_matrices).sum(dim=0)

log_filepath = os.path.join('results', f'{model_name}/{project_name}/metrics')
os.makedirs(log_filepath, exist_ok=True)
logging.basicConfig(filename=os.path.join(log_filepath, f'metrics_log_{eval_area}.txt'),
                    level=logging.INFO,
                    format="%(message)s")

remove_snow = True
precision_per_class, recall_per_class, f1_score_per_class, precision, recall, f1_score = calculate_metrics_from_conf_matrix(summed_conf_matrix, method='weighted', remove_snow=True)

logging.info(f"macro: precision={precision:.4f}, recall={recall:.4f}, f1-score={f1_score:.4f}")
logging.info("")

precision_per_class, recall_per_class, f1_score_per_class, precision, recall, f1_score = calculate_metrics_from_conf_matrix(summed_conf_matrix, method='macro', remove_snow=True)
logging.info(f"weighted: precision={precision:.4f}, recall={recall:.4f}, f1-score={f1_score:.4f}")
logging.info("")

num_classes = len(DynamicWorldLabels)-1 if remove_snow else len(DynamicWorldLabels)
for i in range(num_classes):
    logging.info(f"Class {i}: {DynamicWorldLabels(i).name}")
    logging.info(f"  Precision: {precision_per_class[i]:.4f}")
    logging.info(f"  Recall: {recall_per_class[i]:.4f}")
    logging.info(f"  F1-Score: {f1_score_per_class[i]:.4f}")
    logging.info("")

print(f"Metrics for {eval_area} have been logged to {os.path.join(log_filepath, f'metrics_log_{eval_area}.txt')}.")

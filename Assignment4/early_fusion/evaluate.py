from util.eval import calculate_metrics_from_conf_matrix
from util.tools import load_params
from util.visualization import visualize_dw_type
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
model_name = config['model_name']
project_name = config['project_name']
project_timestamp = config['timestamp']
num_classes = len(DynamicWorldLabels)
device = config['device']
device = torch.device(device)
results_path = f'results/EarlyFusion_CNN_{project_timestamp}/EarlyFusion_CNN_{project_timestamp}_predicted_DW.h5'

# plot the predicted DW labels for each month
with h5py.File(results_path, 'r') as file:
    plot_savepath = os.path.join('results', project_name, 'plots')
    os.makedirs(plot_savepath, exist_ok=True)
    for month in month_list:
        output_dw = file[month][...]

        visualize_dw_type(output_dw,
                        title=f'Predicted DynamicWorld Labels on {month}',
                        title_loc='bottom',
                        savepath=os.path.join(plot_savepath, f"predicted_DW_{month}.png"),
                        show=False)


confusion_matrices = []

with h5py.File(results_path, 'r') as predicted_dw, h5py.File('data_raw/test_DW_new.h5', 'r') as true_dw, \
    h5py.File('data/test_merged.h5', 'r') as original_file:
    for month in tqdm(month_list, desc='Calculating the labels monthly'):

        # Load ground truth DW and predicted DW
        y_pred = predicted_dw[month][...]
        y_true = true_dw[month][...]
        original_data = original_file[month][...]
        S2_data = original_data[:,:,:4]
        S1_data = original_data[:,:,4:]

        # find where S2 are not all 1 along the channel axis & S1 are not nan
        valid_mask = np.all(S2_data != 1, axis=-1) & np.all(~np.isnan(S1_data), axis=-1)
        
        # Select the valid evaluation area

        non_nodata_mask = (y_true != 9)
        valid_area = np.squeeze(valid_mask) & np.squeeze(non_nodata_mask)

        # Calcuate the ground truth DW and predicted DW within valid area
        valid_y_pred = torch.from_numpy(y_pred[valid_area]).to(device)
        valid_y_true = torch.from_numpy(y_true[valid_area]).to(device).squeeze()

        assert torch.all((valid_y_pred >= 0) & (valid_y_pred < num_classes)), f"y_pred contains invalid values: {valid_y_pred.unique()}"
        assert torch.all((valid_y_true >= 0) & (valid_y_true < num_classes)), f"y_true contains invalid values: {valid_y_true.unique()}"

        conf_matrix_metric = ConfusionMatrix(task="multiclass", num_classes=num_classes).to(device)

        conf_matrix = conf_matrix_metric(valid_y_pred, valid_y_true)
        confusion_matrices.append(conf_matrix)

        ##########################################################################
        log_filepath = os.path.join('results', f'{project_name}/metrics')
        log_file = os.path.join(log_filepath, f'metrics_log_all_{month}.txt')
        logger = logging.getLogger(f"metrics_{month}")
        logger.setLevel(logging.INFO)

        handler = logging.FileHandler(log_file)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)

        precision_per_class, recall_per_class, f1_score_per_class, precision, recall, f1_score = calculate_metrics_from_conf_matrix(
            conf_matrix, method='macro')

        logger.info(f"macro: precision={precision:.4f}, recall={recall:.4f}, f1-score={f1_score:.4f}")
        logger.info("")

        # num_classes = len(DynamicWorldLabels)-1 if remove_snow else len(DynamicWorldLabels)
        for i in range(num_classes):
            logger.info(f"Class {i}: {DynamicWorldLabels(i).name}")
            logger.info(f"  Precision: {precision_per_class[i]:.4f}")
            logger.info(f"  Recall: {recall_per_class[i]:.4f}")
            logger.info(f"  F1-Score: {f1_score_per_class[i]:.4f}")
            logger.info("")
        ##########################################################################


summed_conf_matrix = torch.stack(confusion_matrices).sum(dim=0)

log_filepath = os.path.join('results', f'{project_name}/metrics')
os.makedirs(log_filepath, exist_ok=True)
logging.basicConfig(filename=os.path.join(log_filepath, f'metrics_log_all.txt'),
                    level=logging.INFO,
                    format="%(message)s")

remove_snow = True
precision_per_class, recall_per_class, f1_score_per_class, precision, recall, f1_score = calculate_metrics_from_conf_matrix(summed_conf_matrix, method='weighted', remove_snow=True)

logging.info(f"weighted: precision={precision:.4f}, recall={recall:.4f}, f1-score={f1_score:.4f}")
logging.info("")

precision_per_class, recall_per_class, f1_score_per_class, precision, recall, f1_score = calculate_metrics_from_conf_matrix(summed_conf_matrix, method='macro', remove_snow=True)
logging.info(f"macro: precision={precision:.4f}, recall={recall:.4f}, f1-score={f1_score:.4f}")
logging.info("")

num_classes = len(DynamicWorldLabels)-1 if remove_snow else len(DynamicWorldLabels)
for i in range(num_classes):
    logging.info(f"Class {i}: {DynamicWorldLabels(i).name}")
    logging.info(f"  Precision: {precision_per_class[i]:.4f}")
    logging.info(f"  Recall: {recall_per_class[i]:.4f}")
    logging.info(f"  F1-Score: {f1_score_per_class[i]:.4f}")
    logging.info("")

print(f"Metrics for all have been logged to {os.path.join(log_filepath, f'metrics_log_all.txt')}.")

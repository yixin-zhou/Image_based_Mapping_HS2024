from util.eval import model_eval
from util.tools import load_params
from util.dw_type import DynamicWorldLabels
import h5py
import os
import numpy as np
from tqdm import tqdm
from torchmetrics.classification import MultilabelConfusionMatrix
from torchmetrics.functional import precision
from torchmetrics.functional import precision_recall_fscore_support
import logging


config = load_params()
month_list = config['month_list']
eval_area = config['eval_area']
model_name = config['model_name']
project_name = config['project_name']
num_classes = len(DynamicWorldLabels)
results_path = os.path.join('results', model_name, project_name, f'{project_name}_predicted_DW.h5')

confusion_matrices = []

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
        valid_y_pred = torch.from_numpy(y_pred[valid_area])
        valid_y_true = torch.from_numpy(y_true[valid_area]).to(device)

        assert torch.all((valid_y_pred >= 0) & (valid_y_pred < num_classes_main)), f"dw_patch contains invalid values: {dw_patch.unique()}"
        assert torch.all((valid_y_true >= 0) & (valid_y_true < num_classes_main)), f"dw_patch contains invalid values: {dw_patch.unique()}"

        conf_matrix_metric = ConfusionMatrix(task="multiclass", num_classes=num_classes)

        conf_matrix = conf_matrix_metric(predictions, ground_truth)
        confusion_matrices.append(conf_matrix)


summed_conf_matrix = torch.stack(confusion_matrices).sum(dim=0)

logging.basicConfig(filename="metrics_log.txt", level=logging.INFO, format="%(message)s")

precision, recall, f1_score, _ = precision_recall_fscore_support(
    summed_conf_matrix,
    task="multiclass",
    num_classes=num_classes,
    average='macro'
)
logging.info(f"macro: precision={precision:.4f}, recall={recall:.4f}, f1-score={f1_score:.4f}")
logged.info("")


precision, recall, f1_score, _ = precision_recall_fscore_support(
    summed_conf_matrix,
    task="multiclass",
    num_classes=num_classes,
    average='weighted'
)
logging.info(f"weighted: precision={precision:.4f}, recall={recall:.4f}, f1-score={f1_score:.4f}")
logged.info("")

precision_per_class, recall_per_class, f1_score_per_class, _ = precision_recall_fscore_support(
    summed_conf_matrix,
    task="multiclass",
    num_classes=num_classes,
    average=None  # Use None to calculate metrics for each class individually
)


for i in range(num_classes):
    logging.info(f"Class {i}: {DynamicWorldLabels(i).name}")
    logging.info(f"  Precision: {precision_per_class[i]:.4f}")
    logging.info(f"  Recall: {recall_per_class[i]:.4f}")
    logging.info(f"  F1-Score: {f1_score_per_class[i]:.4f}")
    logging.info("")

print(f"Metrics for {eval_area} have been logged to metrics_log.txt,")
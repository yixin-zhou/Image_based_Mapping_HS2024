from torchmetrics.classification import MulticlassRecall, MulticlassPrecision, MulticlassF1Score, CohenKappa
from torchmetrics.functional import precision
from util.dw_type import DynamicWorldLabels
from util.tools import check_array_type, load_params
import torch
from collections import defaultdict
import h5py
import numpy as np

# Load configuration
config = load_params()
month_list = config['month_list']

def compute_metrics(metric_class, num_classes, y_true, y_pred, averages, device):
    metric_results = {}
    for avg in averages:
        metric = metric_class(num_classes=num_classes, average=avg).to(device)
        score = metric(y_true, y_pred)
        metric_results[avg if avg else "per class"] = score
    return metric_results


def results2txt(results, filepath, labels=DynamicWorldLabels):
    with open(filepath, 'w') as f:
        for month in month_list:
            f.write(f'Evaluation results for {month}:\n')
            
            for i in range(len(labels) - 1):
                f.write(labels(i).name + ',')
            f.write(labels(len(labels) - 1).name + '\n')

            # write into per class precision, recall and f1-score
            metrics = ['precision', 'recall', 'f1-score']
            for metric in metrics:
                f.write(metric + ',')
                metric_per_class = results[metric][month]['per class'].cpu().numpy()
                for class_precision in metric_per_class[:-1]:
                    f.write(str(class_precision) + ',')
                f.write(str(metric_per_class[-1]) + '\n')

            f.write('\n')
            for metric in metrics:
                macro_metric = results[metric][month]['macro']
                weighted_metric = results[metric][month]['weighted']
                f.write(f'macro {metric}={macro_metric}, weighted {metric}={weighted_metric}\n')

            kappa = results['kappa'][month]
            f.write(f'kappa={kappa}\n')
            f.write('\n')


def model_eval(y_true_path, y_pred_path, filepath, valid_area_mask=None, labels=DynamicWorldLabels, device='cuda'):
    num_classes = len(DynamicWorldLabels)
    results = defaultdict(lambda: defaultdict(dict))
    averages = [None, "macro", "weighted"]
    
    for month in month_list:
        with h5py.File(y_true_path, 'r') as f:
            y_true_CLOUD = f[month][:, :, 6]
            y_true_DW = f[month][:, :, 7]

        with h5py.File(y_pred_path, 'r') as f:
            y_pred_DW = f[month][:]

        # Generate valid_area_mask: valid_area & non-cloudy & valid dw
        with h5py.File('data/test_valid_mask.h5', 'r') as f:
            valid_mask = f['valid_mask'][:]
        non_cloudy_mask = np.squeeze(y_true_CLOUD != 1)
        valid_dw_mask = np.squeeze(y_true_DW != 9)

        valid_area_mask = valid_mask & non_cloudy_mask & valid_dw_mask
        valid_mask = None; non_cloudy_mask = None; valid_dw_mask = None


        # Filter the valid area
        if check_array_type(y_true_DW) == 'unknown' or check_array_type(y_pred_DW) == 'unknown':
            raise ValueError("The input array(y_true, y_pred and valid_area_mask) should be ndarray or tensor.")

        # Convert the ndarray to torch.tensor， make sure that all the implementations are carried out on GPU
        y_true = torch.from_numpy(y_true_DW).to(device) if check_array_type(y_true_DW) == 'ndarray' else y_true
        y_pred = torch.from_numpy(y_pred_DW).to(device) if check_array_type(y_pred_DW) == 'ndarray' else y_pred

        assert y_pred.shape == y_true.shape, "The shape of two input array is different."

        if valid_area_mask is not None and check_array_type(valid_area_mask) == 'ndarray':
            mask = torch.from_numpy(valid_area_mask).to(device)
            y_true = y_true[mask]
            y_pred = y_pred[mask]

        # Precision
        results["precision"][month] = compute_metrics(MulticlassPrecision, num_classes, y_true, y_pred, averages, device)

        # Recall
        results["recall"][month] = compute_metrics(MulticlassRecall, num_classes, y_true, y_pred, averages, device)

        # F1-Score
        results["f1-score"][month] = compute_metrics(MulticlassF1Score, num_classes, y_true, y_pred, averages, device)

        # Kappa
        kappa = CohenKappa(num_classes=num_classes, task="multiclass").to(device)
        results["kappa"][month] = kappa(y_true, y_pred)

    results2txt(results, filepath)
    print(f'The evalution metrics have been saved to {filepath}')
    return results


def calculate_metrics_from_conf_matrix(conf_matrix, method="weighted", remove_snow=False):
    """
    Calculate precision, recall, and F1-score from a confusion matrix.

    Args:
        conf_matrix (torch.Tensor): A confusion matrix of shape (num_classes, num_classes).
        num_classes (int): Number of classes.
        method (str): Method to calculate overall metrics. Options are "weighted" or "macro".

    Returns:
        precision_per_class (torch.Tensor): Precision for each class.
        recall_per_class (torch.Tensor): Recall for each class.
        f1_score_per_class (torch.Tensor): F1-score for each class.
    """
    if remove_snow:
        conf_matrix = conf_matrix[:-1, :-1]

    # True Positives (TP) - Diagonal values
    TP = torch.diag(conf_matrix)

    # False Positives (FP) - Column sum minus TP
    FP = conf_matrix.sum(dim=0) - TP

    # False Negatives (FN) - Row sum minus TP
    FN = conf_matrix.sum(dim=1) - TP

    total_samples = conf_matrix.sum()

    epsilon = 1e-7
    precision_per_class = TP / (TP + FP + epsilon)
    recall_per_class = TP / (TP + FN + epsilon)
    f1_score_per_class = 2 * (precision_per_class * recall_per_class) / (
                precision_per_class + recall_per_class + epsilon)

    if method == "macro":
        precision = precision_per_class.mean()
        recall = recall_per_class.mean()
        f1_score = f1_score_per_class.mean()

    elif method == "weighted":
        weights = conf_matrix.sum(dim=1) / total_samples
        precision = (precision_per_class * weights).sum()
        recall = (recall_per_class * weights).sum()
        f1_score = (f1_score_per_class * weights).sum()
    else:
        raise ValueError("Method must be either 'macro' or 'weighted'")

    return precision_per_class, recall_per_class, f1_score_per_class, precision, recall, f1_score

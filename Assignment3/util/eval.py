from torchmetrics.classification import MulticlassRecall, MulticlassPrecision, MulticlassF1Score, CohenKappa
from torchmetrics.functional import precision

from util.dw_type import DynamicWorldLabels
from util.tools import check_array_type
import torch
from collections import defaultdict


def compute_metrics(metric_class, num_classes, y_true, y_pred, averages, device):
    metric_results = {}
    for avg in averages:
        metric = metric_class(num_classes=num_classes, average=avg).to(device)
        score = metric(y_true, y_pred)
        metric_results[avg if avg else "per class"] = score
    return metric_results


def results2txt(results, filepath, labels=DynamicWorldLabels):
    with open(filepath, 'w') as f:
        for i in range(len(labels) - 1):
            f.write(labels(i).name + ',')
        f.write(labels(len(labels) - 1).name + '\n')

        # write into per class precision, recall and f1-score
        metrics = ['precision', 'recall', 'f1-score']
        for metric in metrics:
            f.write(metric + ',')
            metric_per_class = results[metric]['per class'].cpu().numpy()
            for class_precision in metric_per_class[:-1]:
                f.write(str(class_precision) + ',')
            f.write(str(metric_per_class[-1]) + '\n')

        f.write('\n')
        for metric in metrics:
            macro_metric = results[metric]['macro']
            weighted_metric = results[metric]['weighted']
            f.write(f'macro {metric}={macro_metric}, weighted {metric}={weighted_metric}\n')

        kappa = results['kappa']
        f.write(f'kappa={kappa}\n')


def model_eval(y_true, y_pred, filepath, valid_area_mask=None, labels=DynamicWorldLabels, device='cuda'):
    if check_array_type(y_true) == 'unknown' or check_array_type(y_pred) == 'unknown':
        raise ValueError("The input array(y_true, y_pred and valid_area_mask) should be ndarray or tensor.")

        # Convert the ndarray to torch.tensor， make sure that all the implementations are carried out on GPU
    y_true = torch.from_numpy(y_true).to(device) if check_array_type(y_true) == 'ndarray' else y_true
    y_pred = torch.from_numpy(y_pred).to(device) if check_array_type(y_pred) == 'ndarray' else y_pred

    assert y_pred.shape == y_true.shape, "The shape of two input array is different."

    if valid_area_mask is not None and check_array_type(valid_area_mask) == 'ndarray':
        mask = torch.from_numpy(valid_area_mask).to(device)
        y_true = y_true[mask]
        y_pred = y_pred[mask]

    num_classes = len(DynamicWorldLabels)
    results = defaultdict(lambda: defaultdict(dict))
    averages = [None, "macro", "weighted"]

    # Precision
    results["precision"] = compute_metrics(MulticlassPrecision, num_classes, y_true, y_pred, averages, device)

    # Recall
    results["recall"] = compute_metrics(MulticlassRecall, num_classes, y_true, y_pred, averages, device)

    # F1-Score
    results["f1-score"] = compute_metrics(MulticlassF1Score, num_classes, y_true, y_pred, averages, device)

    # Kappa
    kappa = CohenKappa(num_classes=num_classes, task="multiclass").to(device)
    results["kappa"] = kappa(y_true, y_pred)

    results2txt(results, filepath)
    print(f'The evalution metrics have been saved to {filepath}')
    return results


# def plot_ROC(y_true, y_pred_prob, labels=DynamicWorldLabels, savepath=None, show=True):
#     if check_array_type(y_true) == 'unknown' or check_array_type(y_pred_prob) == 'unknown':
#         raise ValueError("The input array(y_true, y_pred and valid_area_mask) should be ndarray or tensor.")
#
#     # Convert the ndarray to numpy.ndarray， make sure that all the implementations are carried out on CPU
#     y_true = torch.from_numpy(y_true).cpu() if check_array_type(y_true) == 'tensor' else y_true
#     y_pred = torch.from_numpy(y_pred_prob).cpu() if check_array_type(y_pred_prob) == 'ndarray' else y_pred_prob
#
#     assert y_pred.shape == y_true.shape, "The shape of two input array is different."





#
# if __name__ == '__main__':
#     y1 = torch.randint(0, 11, size=(16000, 16000)).to('cuda')
#     y2 = torch.randint(0, 9, size=(16000, 16000)).to('cuda')
#     model_eval(y1, y2, 'test.txt')

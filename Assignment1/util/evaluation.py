from sklearn.metrics import confusion_matrix, cohen_kappa_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns


def model_performance(gt: np.ndarray, pred: np.ndarray, avg_method: str, labels: list, valid_area_mask: np.ndarray,
                      month, output_dic=None, skip_values=None):
    '''
    Compute classification performance metrics and generate a confusion matrix heatmap along with evaluation results.
    :param gt:
        Ground truth array containing the true class labels.
    :param pred:
        Prediction array containing the predicted class labels by the model.
    :param avg_method:
        The averaging method for calculating metrics. Must be one of 'micro', 'macro', or 'weighted'.
    :param labels:
        List of class labels, which will be used for labeling the confusion matrix's axes.
    :param valid_area_mask:
        A boolean array where True represents valid pixels and False represents invalid pixels.
    :param output_dic:
        Directory where the output results (heatmap and evaluation metrics) will be saved. If provided, results will be saved.
    :param skip_values:
        A list of class values that should be skipped from both the ground truth and prediction arrays. If provided, these values will be ignored during evaluation.

    :return metrics
        A dictionary containing the following performance metrics:
        - 'accuracy' : Accuracy of the model.
        - 'precision' : Precision of the model.
        - 'recall' : Recall of the model.
        - 'f1-score' : F1-score of the model.
        - 'kappa' : Cohen's Kappa score for agreement.
    '''
    assert gt.shape == pred.shape == valid_area_mask.shape, "The shapes of the ground truth, prediction, and valid_area_mask arrays should be the same."
    if avg_method not in ['micro', 'macro', 'weighted']:
        raise ValueError(f"Invalid avg_method '{avg_method}'. Expected one of: 'micro', 'macro', 'weighted'.")

    if skip_values is None:
        skip_values = []

    # Apply the valid area mask
    mask = valid_area_mask & ~np.isin(gt, skip_values)
    gt_filtered = gt[mask]
    pred_filtered = pred[mask]

    accuracy = accuracy_score(gt_filtered, pred_filtered)
    precision = precision_score(gt_filtered, pred_filtered, average=avg_method)
    recall = recall_score(gt_filtered, pred_filtered, average=avg_method)
    f1 = f1_score(gt_filtered, pred_filtered, average=avg_method)
    cm = confusion_matrix(gt_filtered, pred_filtered, labels=np.arange(len(labels)))

    metrics = {'accuracy': accuracy,
               'precision': precision,
               'recall': recall,
               'f1-score': f1}

    if output_dic is not None:
        os.makedirs(output_dic, exist_ok=True)
        metric_savepath = os.path.join(output_dic, f'evaluation_metrics_{month}.txt')
        heatmap_savepath = os.path.join(output_dic, f'heatmap_{month}')

        with open(metric_savepath, 'w') as file:
            file.write(f'average method of metrics is {avg_method}\n')
            file.write(f'Accuracy: {accuracy}\n')
            file.write(f'Precision: {precision}\n')
            file.write(f'Recall: {recall}\n')
            file.write(f'F1-score: {f1}\n')

        print(f'The performance evaluation metrics are exported to {metric_savepath}')

        plt.figure(figsize=(8, 6))
        sns.set_context("notebook", font_scale=1.2)
        ax = sns.heatmap(cm, annot=True, fmt="d", cmap="plasma", cbar_kws={'label': 'No. of reference points'},
                         xticklabels=labels, yticklabels=labels, linewidths=0.5, linecolor='black')

        cbar = ax.collections[0].colorbar
        cbar.outline.set_edgecolor('black')
        cbar.outline.set_linewidth(1)

        plt.title(f'Precision = {precision:.3f}; F1-score = {f1:.3f}', fontsize=16)
        plt.xlabel('Predicted', fontsize=14)
        plt.ylabel('Reference', fontsize=14)

        plt.tight_layout()
        plt.savefig(heatmap_savepath, dpi=300, bbox_inches='tight')
        plt.show()

        print(f'The classification heatmap are exported to {heatmap_savepath}')

    return metrics




if __name__ == '__main__':
    np.random.seed(42)
    labels = [f'Class {i}' for i in range(10)]
    n_samples = 100

    gt = np.random.choice(np.arange(10), size=n_samples)
    pred = np.random.choice(np.arange(10), size=n_samples)

    output_dir = 'output_test'
    metrics = model_performance(gt, pred, avg_method='macro', labels=labels, output_dic=output_dir)

    print("Evaluation metrics:", metrics)
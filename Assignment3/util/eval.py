import torch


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

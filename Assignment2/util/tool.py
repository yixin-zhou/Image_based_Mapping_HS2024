import torch
import numpy as np
import random
import os


def check_array_type(arr):
    '''
    This function serve as the purpose to determine the type of the input array.
    :param arr: the input array to be determined
    :return: 'tensor', 'ndarray' or 'unknown'
    '''
    if isinstance(arr, np.ndarray):
        return 'ndarray'
    elif isinstance(arr, torch.Tensor):
        return 'tensor'
    else:
        return 'unknown'


# https://github.com/qhd1996/seed-everything
def seed(TORCH_SEED):
    random.seed(TORCH_SEED)
    os.environ['PYTHONHASHSEED'] = str(TORCH_SEED)
    np.random.seed(TORCH_SEED)
    torch.manual_seed(TORCH_SEED)
    torch.cuda.manual_seed_all(TORCH_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description="Train a U-Net model")
    
    parser.add_argument("--model_name", default="baselineUnet_NO_SAR", type=str, help="Model name")
    parser.add_argument("--save_space", default="result/baselineUnet_NO_SAR", type=str, help="Save directory")
    parser.add_argument("--wandb_key", default="78ca1f862ad9d2da640d58d1d18e1162a9358659", type=str, help="Wandb API key")
    parser.add_argument("--seed", default=42, type=int, help="Random seed")
    parser.add_argument("--sar", action='store_true', help="Use SAR data if specified")
    parser.add_argument("--raw_col", action='store_true', help="Use raw color data if specified")
    parser.add_argument("--patch_size", default=128, type=int, help="Patch size for training")
    parser.add_argument("--stride", default=64, type=int, help="Stride for sliding window")
    parser.add_argument("--batch_size", default=128, type=int, help="Batch size for training")
    parser.add_argument("--num_workers", default=10, type=int, help="Number of data loader workers")
    parser.add_argument("--num_epochs", default=100, type=int, help="Number of training epochs")
    parser.add_argument("--learning_rate", default=1e-3, type=float, help="Learning rate")

    args = parser.parse_args()
    return args
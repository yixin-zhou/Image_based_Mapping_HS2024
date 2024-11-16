import h5py
import torch
import numpy as np
import random
import os
import yaml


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


def load_params(filepath='params.yaml'):
    with open(filepath) as file:
        params = yaml.safe_load(file)
    return params
import json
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


def load_invalid_indices(timestamp):
    invalid_indices_dict = {}
    for i in range(1,4):
        json_filename_train = f'data/reorganized/train{i}_train_{timestamp}_invalid_indices.json'
        json_filenames_val = f'data/reorganized/train{i}_validation_{timestamp}_invalid_indices.json'
        with open(json_filename_train,'r') as f:
            invalid_indices = json.load(f)
            invalid_indices_dict[f'train{i}_train'] = invalid_indices
        with open(json_filenames_val,'r') as f:
            invalid_indices = json.load(f)
            invalid_indices_dict[f'train{i}_validation'] = invalid_indices
    return invalid_indices_dict
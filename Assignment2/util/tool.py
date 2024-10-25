import torch
import numpy as np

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

import h5py
import torch
import numpy as np
import random
import os
import cv2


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


def bilinear_interpolate_nan(array, inpaint_radius=32):
    filled_array = np.nan_to_num(array, nan=0.0)
    nan_mask = np.isnan(array).astype(np.uint8) * 255
    filled_array = cv2.inpaint(filled_array.astype(np.float32), nan_mask, inpaint_radius, cv2.INPAINT_TELEA)
    return filled_array


def calculate_SAR_stat():
    files = ['train1', 'train2', 'train3', 'test']
    vv_values = []
    vh_values = []

    for file in files:
        filepath = f'data/S1/{file}_S1_yearly.h5'
        with h5py.File(filepath, 'r') as f:
            sar_array = f['yearly'][:]
            vv_values.append(sar_array[:, :, 0].flatten())
            vh_values.append(sar_array[:, :, 1].flatten())

    vv_values = np.concatenate(vv_values)
    vh_values = np.concatenate(vh_values)

    vv_mean, vv_std = np.nanmean(vv_values), np.nanstd(vv_values)
    vh_mean, vh_std = np.nanmean(vh_values), np.nanstd(vh_values)

    print(f"Global VV_mean={vv_mean}, VV_std={vv_std}, VH_mean={vh_mean}, VH_std={vh_std}")
    return (vv_mean, vh_mean), (vv_std, vh_std)


def channel_num(SAR, extra_feature):
    if SAR:
        if extra_feature:
            return 8
        else:
            return 6
    else:
        if extra_feature:
            return 5
        else:
            return 4


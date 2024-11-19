from torch.utils.data import Dataset
import torch
import h5py
from torchvision import transforms
import numpy as np


def SentinelDataset(Dataset):
    def __init__(self, filepath):
        self.filepath = filepath
        self.patch_size = patch_size
        self.stride = stride
        with h5py.File(filepath, 'r') as f:
            self.height, self.width = f['S1'].shape[:2]
        self.num_patches_x = (self.width - self.patch_size) // self.stride + 1
        self.num_patches_y = (self.height - self.patch_size) // stride + 1
        self.sar_dtype = sar_dtype
        self.rgbnir_dtype = rgbnir_dtype
        self.CH_dtype = CH_dtype
        self.transform = transform
        self.sar = sar
        self.row_col = row_col
        self.extra_feature = extra_feature

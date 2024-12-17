import numpy as np
from torch.utils.data import Dataset
from torchvision.transforms import functional as F
import torch
import h5py
import random


class LateFusionSentinelDataset(Dataset):
    def __init__(self, hdf5_handle, invalid_indices, project_timestamp):
        self.hdf5_handle = hdf5_handle
        self.invalid_indices = invalid_indices
        self.total_patches = hdf5_handle['patches'].shape[0]
        total_indices = [i for i in range(self.total_patches)]
        self.valid_indices = [i for i in total_indices if i not in self.invalid_indices]
        self.project_timestamp = project_timestamp

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        patch = self.hdf5_handle['patches'][actual_idx]
        input_patch = torch.from_numpy(patch).permute(2, 0, 1).long()

        return input_patch


class SentinelDataset(Dataset):
    def __init__(self, filepath, patch_size, stride, invalid_indices, key_combination, project_timestamp, row_col=False):
        self.filepath = filepath
        self.patch_size = patch_size
        self.stride = stride
        with h5py.File(filepath, 'r') as f:
            self.height, self.width = f['Jan'].shape[:2]
        self.num_patches_x = (self.width - self.patch_size) // self.stride + 1
        self.num_patches_y = (self.height - self.patch_size) // stride + 1
        self.row_col = row_col
        self.key_combination = key_combination
        self.all_indices = [
            row * self.num_patches_x + col
            for row in range(self.num_patches_y)
            for col in range(self.num_patches_x)
        ]
        self.valid_indices = [i for i in self.all_indices if i not in invalid_indices]
        self.project_timestamp = project_timestamp

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        row = (actual_idx // self.num_patches_x) * self.stride
        col = (actual_idx % self.num_patches_x) * self.stride

        with h5py.File(self.filepath, 'r') as f:
            input_patch = [f[month][row:row + self.patch_size, col:col + self.patch_size] for month in self.key_combination]
            input_patch = np.stack(input_patch, axis=0)
            if input_patch.shape != (self.project_timestamp, self.patch_size, self.patch_size):
                raise ValueError("The shape of input patch is wrong.")
            input_patch = torch.from_numpy(input_patch)

        if self.row_col:
            return input_patch, row, col
        else:
            return input_patch

import numpy as np
from torch.utils.data import Dataset
import h5py
import torch

class SentinelDataset(Dataset):
    def __init__(self, filepath, patch_size, stride, month, cloud_channel=6, dw_channel=7, row_col=False):
        self.filepath = filepath
        self.patch_size = patch_size
        self.stride = stride
        self.month = month
        self.cloud_channel = cloud_channel
        self.dw_channel = dw_channel
        self.row_col = row_col

        with h5py.File(filepath, 'r') as f:
            self.data_shape = f['all_data'].shape  # shape: (height, width, channels, months)

        self.height, self.width, self.channels, self.num_months = self.data_shape
        self.num_patches_x = (self.width - self.patch_size) // self.stride + 1
        self.num_patches_y = (self.height - self.patch_size) // self.stride + 1

    def __len__(self):
        return self.num_patches_x * self.num_patches_y

    def __getitem__(self, idx):
        patch_row = idx // self.num_patches_x
        patch_col = idx % self.num_patches_x

        with h5py.File(self.filepath, 'r') as f:
            dataset = f['all_data']
            input_patch = dataset[
                patch_row * self.stride:patch_row * self.stride + self.patch_size,
                patch_col * self.stride:patch_col * self.stride + self.patch_size,
                :6,
                self.month
            ]
            cloud_patch = dataset[
                patch_row * self.stride:patch_row * self.stride + self.patch_size,
                patch_col * self.stride:patch_col * self.stride + self.patch_size,
                self.cloud_channel,
                self.month
            ]
            dw_patch = dataset[
                patch_row * self.stride:patch_row * self.stride + self.patch_size,
                patch_col * self.stride:patch_col * self.stride + self.patch_size,
                self.dw_channel,
                self.month
            ]

        cloud_patch[cloud_patch == 2] = 1

        cloud_patch = torch.from_numpy(cloud_patch).squeeze().long()
        dw_patch = torch.from_numpy(dw_patch).squeeze().long()
        input_patch = torch.from_numpy(input_patch).permute(2, 0, 1) 

        if self.row_col:
            return input_patch, cloud_patch, dw_patch, patch_row, patch_col
        else:
            return input_patch, cloud_patch, dw_patch

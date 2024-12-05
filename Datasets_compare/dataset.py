import numpy as np
from torch.utils.data import Dataset
import h5py
import torch

class SentinelDataset(Dataset):
    def __init__(self, handle, cloud_channel=6, dw_channel=7):
        self.handle = handle
        self.cloud_channel = cloud_channel
        self.dw_channel = dw_channel

    def __len__(self):
        return self.handle['patches'].shape[0]

    def __getitem__(self, idx):
        patch = self.handle['patches'][idx]
        input_patch = patch[:, :, :6]
        cloud_patch = patch[:, :, self.cloud_channel]
        cloud_patch[cloud_patch == 2] = 1

        dw_patch = patch[:, :, self.dw_channel]

        cloud_patch = torch.from_numpy(cloud_patch).squeeze().long()
        dw_patch = torch.from_numpy(dw_patch).squeeze().long()
        input_patch = torch.from_numpy(input_patch).permute(2, 0, 1)

        return input_patch, cloud_patch, dw_patch

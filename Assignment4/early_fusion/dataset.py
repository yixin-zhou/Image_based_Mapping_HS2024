from torch.utils.data import Dataset
from torchvision.transforms import functional as F
import torch
import h5py
import random


class EarlyFusionSentinelDataset(Dataset):
    def __init__(self, hdf5_handle, invalid_indices, project_timestamp, mode='train'):
        self.hdf5_handle = hdf5_handle
        self.invalid_indices = invalid_indices
        self.total_patches = hdf5_handle['patches'].shape[0]
        total_indices = [i for i in range(self.total_patches)]
        self.valid_indices = [i for i in total_indices if i not in self.invalid_indices]
        self.project_timestamp = project_timestamp
        self.channel_num = project_timestamp * 6
        self.mode = mode

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        patch = self.hdf5_handle['patches'][actual_idx]
        input_patch = torch.from_numpy(patch[:, :, :self.channel_num]).permute(2, 0, 1)
        label_patch = torch.from_numpy(patch[:, :, -1]).squeeze().long()

        if self.mode != 'test':
            # Introduce random rotation
            angle = random.choice([0, 90, 180, 270])
            input_patch = F.rotate(input_patch, angle)
            label_patch = F.rotate(label_patch.unsqueeze(0), angle).squeeze(0)

            # Introduce random horizontal flip
            if random.random() > 0.7:
                input_patch = F.hflip(input_patch)
                label_patch = F.hflip(label_patch)
            # Introduce random vertical flip
            if random.random() > 0.7:
                input_patch = F.vflip(input_patch)
                label_patch = F.vflip(label_patch)

        return input_patch, label_patch
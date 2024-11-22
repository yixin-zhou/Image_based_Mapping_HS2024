from torch.utils.data import Dataset
import random
import torch
from torchvision.transforms import functional as F
import h5py


class SentinelDataset(Dataset):
    def __init__(self, filepath, patch_size, stride, invalid_indices, month, row_col=False):
        self.filepath = filepath
        self.patch_size = patch_size
        self.stride = stride
        with h5py.File(filepath, 'r') as f:
            self.height, self.width = f['Jan'].shape[:2]
        self.num_patches_x = (self.width - self.patch_size) // self.stride + 1
        self.num_patches_y = (self.height - self.patch_size) // stride + 1
        self.row_col = row_col
        self.month = month
        self.all_indices = [
            row * self.num_patches_x + col
            for row in range(self.num_patches_y)
            for col in range(self.num_patches_x)
        ]
        self.valid_indices = [i for i in self.all_indices if i not in invalid_indices]

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        actual_idx = self.valid_indices[idx]
        row = (actual_idx // self.num_patches_x) * self.stride
        col = (actual_idx % self.num_patches_x) * self.stride

        with h5py.File(self.filepath, 'r') as f:
            input_patch = f[self.month][row:row + self.patch_size, col:col + self.patch_size, :6]
            cloud_patch = f[self.month][row:row + self.patch_size, col:col + self.patch_size, 6]
            cloud_patch[cloud_patch == 2] = 1
            dw_patch = f[self.month][row:row + self.patch_size, col:col + self.patch_size, 7]

        cloud_patch = torch.from_numpy(cloud_patch).squeeze().long()
        dw_patch = torch.from_numpy(dw_patch).squeeze().long()
        input_patch = torch.from_numpy(input_patch).permute(2, 0, 1)

        # Introduce random rotation
        angle = random.choice([0, 90, 180, 270])
        input_patch = F.rotate(input_patch, angle)
        cloud_patch = F.rotate(cloud_patch.unsqueeze(0), angle).squeeze(0)
        dw_patch = F.rotate(dw_patch.unsqueeze(0), angle).squeeze(0)

        if self.row_col:
            return input_patch, cloud_patch, dw_patch, row, col
        else:
            return input_patch, cloud_patch, dw_patch


class SentinelTestDataset(Dataset):
    def __init__(self, filepath, patch_size, stride, month, row_col=False):
        self.filepath = filepath
        self.patch_size = patch_size
        self.stride = stride
        with h5py.File(filepath, 'r') as f:
            self.height, self.width = f['Jan'].shape[:2]
        self.num_patches_x = (self.width - self.patch_size) // self.stride + 1
        self.num_patches_y = (self.height - self.patch_size) // stride + 1
        self.row_col = row_col
        self.month = month
        self.all_indices = [
            row * self.num_patches_x + col
            for row in range(self.num_patches_y)
            for col in range(self.num_patches_x)
        ]
    def __len__(self):
        return len(self.all_indices)

    def __getitem__(self, idx):
        actual_idx = self.all_indices[idx]
        row = (actual_idx // self.num_patches_x) * self.stride
        col = (actual_idx % self.num_patches_x) * self.stride

        with h5py.File(self.filepath, 'r') as f:
            input_patch = f[self.month][row:row + self.patch_size, col:col + self.patch_size, :6]
            cloud_patch = f[self.month][row:row + self.patch_size, col:col + self.patch_size, 6]
            cloud_patch[cloud_patch == 2] = 1
            dw_patch = f[self.month][row:row + self.patch_size, col:col + self.patch_size, 7]

        cloud_patch = torch.from_numpy(cloud_patch).squeeze().long()
        dw_patch = torch.from_numpy(dw_patch).squeeze().long()
        input_patch = torch.from_numpy(input_patch).permute(2, 0, 1)
        
        if self.row_col:
            return input_patch, cloud_patch, dw_patch, row, col
        else:
            return input_patch, cloud_patch, dw_patch

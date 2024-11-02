import torch
from torch.utils.data import Dataset
from torchvision import transforms
import h5py
from torch.utils.data import DataLoader


class NormalizeTransform:
    def __init__(self, sar=False, sar_mean=None, sar_std=None):
        self.rgbnir_transform = transforms.Normalize(mean=[0, 0, 0, 0],
                                                     std=[1 / 255.0, 1 / 255.0, 1 / 255.0, 1 / 255.0])
        self.sar = sar
        self.sar_mean = sar_mean
        self.sar_std = sar_std

    def __call__(self, input_patch, label_patch):
        rgbnir = input_patch[:4, :, :].float()
        rgbnir = self.rgbnir_transform(rgbnir)
        if self.sar:
            vv = input_patch[4, :, :].float()
            vh = input_patch[5, :, :].float()

            vv = (vv - self.sar_mean[0]) / self.sar_std[0]
            vh = (vh - self.sar_mean[1]) / self.sar_std[1]

            input_patch = torch.cat([rgbnir, vv.unsqueeze(0), vh.unsqueeze(0)], dim=0)
        else:
            input_patch = rgbnir

        return input_patch, label_patch


class SentinelDataset(Dataset):
    def __init__(self, filepath, patch_size=128, stride=64,
                 sar_dtype=torch.float32, rgbnir_dtype=torch.uint8,
                 CH_dtype=torch.uint8, transform=None, sar=False, row_col=False):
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

    def __len__(self):
        return self.num_patches_x * self.num_patches_y

    def __getitem__(self, idx):
        row = (idx // self.num_patches_x) * self.stride
        col = (idx % self.num_patches_x) * self.stride

        with h5py.File(self.filepath, 'r') as f:
            sar_patch = f['S1'][row:row+self.patch_size, col:col+self.patch_size, :]
            rgbnir_patch = f['S2'][row:row+self.patch_size, col:col+self.patch_size, :]
            label_patch = f['CH'][row:row+self.patch_size, col:col+self.patch_size, :]

        sar_patch = torch.from_numpy(sar_patch).to(self.sar_dtype)
        rgbnir_patch = torch.from_numpy(rgbnir_patch).to(self.rgbnir_dtype)
        label_patch = torch.from_numpy(label_patch).to(self.CH_dtype)

        if self.sar:
            input_patch = torch.cat([rgbnir_patch, sar_patch], dim=2).permute(2, 0, 1)
        else:
            input_patch = rgbnir_patch.permute(2, 0, 1)

        if torch.isnan(input_patch).any():
            return self.__getitem__((idx + 1) % len(self))

        if self.transform:
            input_patch, label_patch = self.transform(input_patch, label_patch)

        label_patch = label_patch.squeeze()

        if self.row_col:
            return input_patch, label_patch, row, col
        else:
            return input_patch, label_patch
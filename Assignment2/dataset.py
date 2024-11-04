import torch
from torch.utils.data import Dataset
from torchvision import transforms
import h5py
import numpy as np

class NormalizeTransform:
    def __init__(self, sar=False, sar_mean=None, sar_std=None, extra_feature=False):
        self.rgbnir_transform = transforms.Normalize(mean=[0, 0, 0, 0],
                                                     std=[1 / 255.0, 1 / 255.0, 1 / 255.0, 1 / 255.0])
        self.sar = sar
        self.sar_mean = sar_mean
        self.sar_std = sar_std
        self.extra_feature = extra_feature

    def __call__(self, input_patch, label_patch):
        rgbnir = input_patch[:4, :, :].float()
        rgbnir = self.rgbnir_transform(rgbnir)
        if self.sar:
            if not self.extra_feature:
                vv = input_patch[4, :, :].float()
                vh = input_patch[5, :, :].float()

                vv = (vv - self.sar_mean[0]) / self.sar_std[0]
                vh = (vh - self.sar_mean[1]) / self.sar_std[1]

                input_patch = torch.cat([rgbnir, vv.unsqueeze(0), vh.unsqueeze(0)], dim=0)
            else:
                vv = input_patch[4, :, :].float()
                vh = input_patch[5, :, :].float()

                vv = (vv - self.sar_mean[0]) / self.sar_std[0]
                vh = (vh - self.sar_mean[1]) / self.sar_std[1]

                polarization_ratio = input_patch[7, :, :].float()
                ndvi = input_patch[6, :, :].float()

                input_patch = torch.cat([rgbnir, vv.unsqueeze(0),
                                         vh.unsqueeze(0),
                                         polarization_ratio.unsqueeze(0),
                                         ndvi.unsqueeze(0)], dim=0)
        else:
            if not self.extra_feature:
                input_patch = rgbnir
            else:
                ndvi = input_patch[4, :, :].float()
                input_patch = torch.cat([rgbnir, ndvi.unsqueeze(0)], dim=0)

        return input_patch, label_patch


class SentinelDataset(Dataset):
    def __init__(self, filepath, patch_size=128, stride=64,
                 sar_dtype=torch.float32, rgbnir_dtype=torch.uint8,
                 CH_dtype=torch.uint8, transform=None, sar=False, row_col=False, extra_feature=False):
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

    def __len__(self):
        return self.num_patches_x * self.num_patches_y

    def __getitem__(self, idx):
        row = (idx // self.num_patches_x) * self.stride
        col = (idx % self.num_patches_x) * self.stride

        with h5py.File(self.filepath, 'r') as f:
            sar_patch = f['S1'][row:row+self.patch_size, col:col+self.patch_size, :]
            rgbnir_patch = f['S2'][row:row+self.patch_size, col:col+self.patch_size, :]
            label_patch = f['CH'][row:row+self.patch_size, col:col+self.patch_size, :]
            polarization_ratio = (sar_patch[:,:,0] - sar_patch[:,:,1])/(sar_patch[:,:,0] + sar_patch[:,:,1]+1e-6)
            ndvi = (rgbnir_patch[:,:,3] - rgbnir_patch[:,:,0])/(rgbnir_patch[:,:,3] + rgbnir_patch[:,:,0]+1e-6)

            ndvi = np.expand_dims(ndvi, axis=-1)
            polarization_ratio = np.expand_dims(polarization_ratio, axis=-1)

        sar_patch = torch.from_numpy(sar_patch).to(self.sar_dtype)
        rgbnir_patch = torch.from_numpy(rgbnir_patch).to(self.rgbnir_dtype)
        label_patch = torch.from_numpy(label_patch).to(self.CH_dtype)

        ndvi = torch.from_numpy(ndvi).to(torch.float32)
        polarization_ratio = torch.from_numpy(polarization_ratio).to(torch.float32)

        if self.sar:
            if self.extra_feature:
                input_patch = torch.cat([rgbnir_patch, sar_patch, ndvi, polarization_ratio], dim=-1).permute(2, 0, 1)
            else:
                input_patch = torch.cat([rgbnir_patch, sar_patch], dim=-1).permute(2, 0, 1)
        else:
            if self.extra_feature:
                input_patch = torch.cat([rgbnir_patch, ndvi], dim=-1).permute(2, 0, 1)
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


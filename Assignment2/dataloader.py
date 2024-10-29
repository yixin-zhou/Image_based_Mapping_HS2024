import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class RemoteSensingDataset(Dataset):
    def __init__(self, rgbnir_array, sar_array, label_array, patch_size=256, stride=128, transform=None):
        self.rgbnir_array = rgbnir_array
        self.sar_array = sar_array
        self.label_array = label_array
        self.patch_size = patch_size
        self.stride = stride
        self.transform = transform

        self.h, self.w, _ = rgbnir_array.shape
        self.num_patches_x = (self.h - patch_size) // stride + 1
        self.num_patches_y = (self.w - patch_size) // stride + 1

    def __len__(self):
        return self.num_patches_x * self.num_patches_y

    def __getitem__(self, idx):
        x_idx = idx // self.num_patches_y
        y_idx = idx % self.num_patches_y
        x = x_idx * self.stride
        y = y_idx * self.stride

        rgbnir_patch = self.rgbnir_array[x:x + self.patch_size, y:y + self.patch_size, :]
        sar_patch = self.sar_array[x:x + self.patch_size, y:y + self.patch_size, :]
        label_patch = self.label_array[x:x + self.patch_size, y:y + self.patch_size]

        rgbnir_patch = torch.tensor(rgbnir_patch, dtype=torch.float32).permute(2, 0, 1)
        sar_patch = torch.tensor(sar_patch, dtype=torch.float32).permute(2, 0, 1)
        label_patch = torch.tensor(label_patch, dtype=torch.long)

        combined_input = torch.cat([rgbnir_patch, sar_patch], dim=0)

        if self.transform:
            combined_input = self.transform(combined_input)
            label_patch = self.transform(label_patch)

        return combined_input, label_patch


if __name__ == '__main__':
    rgbnir_array = np.random.rand(16000, 16000, 4)
    sar_array = np.random.rand(16000, 16000, 2)
    label_array = np.random.randint(0, 2, (16000, 16000))

    rgbnir_array2 = np.random.rand(16000, 16000, 4)
    sar_array2 = np.random.rand(16000, 16000, 2)
    label_array2 = np.random.randint(0, 2, (16000, 16000))

    rgbnir_array3 = np.random.rand(16000, 16000, 4)
    sar_array3 = np.random.rand(16000, 16000, 2)
    label_array3 = np.random.randint(0, 2, (16000, 16000))

    dataset = RemoteSensingDataset(rgbnir_array, sar_array, label_array, patch_size=256)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4, pin_memory=True)

    for batch in dataloader:
        inputs, labels = batch
        print(inputs.shape, labels.shape)
        break
from torch.utils.data import Dataset
from torchvision import transforms
import h5py
import os

transform = transforms.Compose([
    ##

    transforms.ToTensor()
])

class BasicDataset(Dataset):
    def __init__(self, images_dir, CHs_dir, patch_size=64, overlap=0.2, transform=None):
        self.images_dir = images_dir
        self.CHs_dir = CHs_dir
        self.ids = sorted(os.listdir(images_dir))
        self.patch_size = patch_size
        self.overlap = overlap
        self.stride = int(patch_size*(1-overlap))
        self.transform = transform
        self.idx = 0

        self.patches=[]
        for i, img_path in enumerate(self.ids):
            img = ...
            num_patches = ((img.shape[0] - patch_size) // self.stride + 1) * ((img.shape[1] - patch_size) // self.stride + 1)
            self.patches.extend([(i, num) for num in range(num_patches)])

    def __len__(self):
        return int(len(self.patches)* 0.8)

    def is_valid_patch(self, img_patch, CH_patch):

        return True
    
    def __getitem__(self, i):
        img_id, patch_id = self.patches[self.idx]
        img_data = ...
        CH_data = ...

        row = (patch_id // ((img_data.shape[1] - self.patch_size) // self.stride + 1)) * self.stride
        col = (patch_id % ((img_data.shape[1] - self.patch_size) // self.stride + 1)) * self.stride
        img_patch = img_data[row:row + self.patch_size, col:col + self.patch_size]
        CH_patch = CH_data[row:row + self.patch_size, col:col + self.patch_size]

        if self.is_valid_patch(img_patch, CH_patch):
            self.idx += 1

            if self.transform:
                img_patch = self.transform(img_patch)
                CH_patch = self.transform(CH_patch)

            return img_patch, CH_patch
        
        else:
            self.idx += 1
            return self.__getitem__(self.idx)

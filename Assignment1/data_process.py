import h5py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
file_list = ['/scratch2/IBM_Group3/data/train1_S2.h5', '/scratch2/IBM_Group3/data/train2_S2.h5', '/scratch2/IBM_Group3/data/train3_S2.h5']
    
R_max = 2370.96
R_min = 0
G_max = 1886.08
G_min = 0
B_max = 1533.64
B_min = 0
N_max = 3918.24
N_min = 0

# Calculate the normalized values and save them to new h5 files
for filepath in file_list:
    with h5py.File(filepath, 'r') as file:
        with h5py.File(filepath.replace('_S2', '_S2_normalized'), 'a') as file_normalized:

            for index, month in enumerate(tqdm(month_list, desc=f"Processing months for {filepath}")):
                slice_RGBN = file[month]
                # print(slice_RGBN.shape)
                # print(slice_RGBN.ndim)

                if not isinstance(slice_RGBN, np.ndarray):
                    slice_RGBN = slice_RGBN[()]
        
                slice_RGBN_normalized = np.zeros_like(slice_RGBN)

                # Normalize each band using the max and min values
                slice_RGBN_normalized[:, :, 0] = np.clip((slice_RGBN[:, :, 0] - R_min) / (R_max - R_min) * 255, 0, 255)
                slice_RGBN_normalized[:, :, 1] = np.clip((slice_RGBN[:, :, 1] - G_min) / (G_max - G_min) * 255, 0, 255)
                slice_RGBN_normalized[:, :, 2] = np.clip((slice_RGBN[:, :, 2] - B_min) / (B_max - B_min) * 255, 0, 255)
                slice_RGBN_normalized[:, :, 3] = np.clip((slice_RGBN[:, :, 3] - N_min) / (N_max - N_min) * 255, 0, 255)
                slice_RGBN_normalized = slice_RGBN_normalized.astype(np.uint8)  # Convert to uint8 after processing
                # print(slice_RGBN_normalized.shape)
                # print(slice_RGBN_normalized.dtype)
                # print(slice_RGBN_normalized.max())
                # print(slice_RGBN_normalized.min())
                # print(slice_RGBN_normalized)
                file_normalized.create_dataset(month, data=slice_RGBN_normalized, compression="gzip", compression_opts=5)

            print(f"Downsampled and normalized data {filepath} has been saved to {filepath.replace('_S2', '_S2_normalized')}")
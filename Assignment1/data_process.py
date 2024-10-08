import h5py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
filepath_list = ['/scratch2/IBM_Group3/data/train1_S2.h5', '/scratch2/IBM_Group3/data/train2_S2.h5', '/scratch2/IBM_Group3/data/train3_S2.h5']
percentile = 95
data_band_R = []
data_band_G = []
data_band_B = []
data_band_N = []

# for filepath in filepath_list:
#     with h5py.File(filepath) as file:
#         for index, month in enumerate(tqdm(month_list, desc=f"Processing months for {filepath}")):
#             slice_RGBN = file[month][()]
            
#             # apppend each band's data to the list
#             data_band_R.append(slice_RGBN[:, :, 0].flatten())
#             data_band_G.append(slice_RGBN[:, :, 1].flatten())
#             data_band_B.append(slice_RGBN[:, :, 2].flatten())
#             data_band_N.append(slice_RGBN[:, :, 3].flatten())

#             slice_RGBN = None

# data_band_R = np.concatenate(data_band_R, axis=0)
# R_max = np.percentile(data_band_R, percentile)
# R_min = np.min(data_band_R)
# # free memory of data_band_R
# data_band_R = None

# data_band_G = np.concatenate(data_band_G, axis=0)
# G_max = np.percentile(data_band_G, percentile)
# G_min = np.min(data_band_G)
# data_band_G = None

# data_band_B = np.concatenate(data_band_B, axis=0)
# B_max = np.percentile(data_band_B, percentile)
# B_min = np.min(data_band_B)
# data_band_B = None

# data_band_N = np.concatenate(data_band_N, axis=0)
# N_max = np.percentile(data_band_N, percentile)
# N_min = np.min(data_band_N)
# data_band_N = None

# print(f"R_min: {R_min}, R_max: {R_max}")
# print(f"G_min: {G_min}, G_max: {G_max}")
# print(f"B_min: {B_min}, B_max: {B_max}")
# print(f"N_min: {N_min}, N_max: {N_max}")

R_max = 2416.0
R_min = 0
G_max = 1936.0
G_min = 0
B_max = 1578.0
B_min = 0
N_max = 3960.0
N_min = 0

# Calculate the normalized values and save them to new h5 files
for filepath in filepath_list:
    # get the file name without suffix and its parent directory
    filename = os.path.basename(filepath).split('.')[0]
    parent_dir = os.path.dirname(filepath)
    os.makedirs(os.path.join(parent_dir, 'data_normalized'), exist_ok=True)
    processed_filepath = os.path.join(parent_dir, 'data_normalized', f"{filename}_normalized.h5")

    with h5py.File(filepath, 'r') as file:
        with h5py.File(processed_filepath, 'a') as file_normalized:

            for index, month in enumerate(tqdm(month_list, desc=f"Processing months for {filename}")):
                slice_RGBN = file[month]
                if not isinstance(slice_RGBN, np.ndarray):
                    slice_RGBN = slice_RGBN[()]
        
                slice_RGBN_normalized = np.zeros_like(slice_RGBN)

                # Normalize each band using the max and min values
                slice_RGBN_normalized[:, :, 0] = np.clip((slice_RGBN[:, :, 0] - R_min) / (R_max - R_min) * 255, 0, 255).astype(np.uint8)
                slice_RGBN_normalized[:, :, 1] = np.clip((slice_RGBN[:, :, 1] - G_min) / (G_max - G_min) * 255, 0, 255).astype(np.uint8)
                slice_RGBN_normalized[:, :, 2] = np.clip((slice_RGBN[:, :, 2] - B_min) / (B_max - B_min) * 255, 0, 255).astype(np.uint8)
                slice_RGBN_normalized[:, :, 3] = np.clip((slice_RGBN[:, :, 3] - N_min) / (N_max - N_min) * 255, 0, 255).astype(np.uint8)
                slice_RGBN_normalized = slice_RGBN_normalized.astype(np.float16)

                # calculate NDVI and append to the slice as the 5th channel
                NDVI = (slice_RGBN_normalized[:, :, 3] - slice_RGBN_normalized[:, :, 0]) / (slice_RGBN_normalized[:, :, 3] + slice_RGBN_normalized[:, :, 0]+1e-6)
                slice_RGBNN_normalized = np.concatenate((slice_RGBN_normalized, NDVI[:, :, np.newaxis]), axis=-1)

                file_normalized.create_dataset(month, data=slice_RGBNN_normalized, compression="gzip", compression_opts=5)

        print(f"Normalized and processed data {filename} saved to {processed_filepath}")
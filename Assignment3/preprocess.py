from util.dw_type import DynamicWorldLabels
from util.tools import load_params
import h5py
import numpy as np
import os
from tqdm import tqdm

def normalize_Sentinel(config):
    months = config['month_list']
    files = config['files']
    for file in files:
        S1_filename = os.path.join('data', f'{file}_S1.h5')
        S2_filename = os.path.join('data', f'{file}_S2.h5')
        norm_S1_filename = S1_filename.replace('.h5', '_norm.h5')
        norm_S2_filename = S2_filename.replace('.h5', '_norm.h5')

        vh_min = config['norm_params']['S1']['VH']['min']
        vh_max = config['norm_params']['S1']['VH']['max']
        vv_min = config['norm_params']['S1']['VV']['min']
        vv_max = config['norm_params']['S1']['VV']['max']

        R_min = config['norm_params']['S2']['R']['min']
        R_max = config['norm_params']['S2']['R']['max']
        G_min = config['norm_params']['S2']['G']['min']
        G_max = config['norm_params']['S2']['G']['max']
        B_min = config['norm_params']['S2']['B']['min']
        B_max = config['norm_params']['S2']['B']['max']
        NIR_min = config['norm_params']['S2']['NIR']['min']
        NIR_max = config['norm_params']['S2']['NIR']['max']

        chunk_size = config['hdf5_chunk_size']

        with h5py.File(S1_filename, 'r') as s1:
            with h5py.File(norm_S1_filename, 'w') as norm_s1:
                for month in tqdm(months, desc=f'Normalizing the {S1_filename}'):
                    normalized_vv = (s1[month][:, :, 0] - vv_min) / (vv_max - vv_min)
                    normalized_vh = (s1[month][:, :, 1] - vh_min) / (vh_max - vh_min)

                    normalized_vv = np.clip(normalized_vv, 0, 1)
                    normalized_vh = np.clip(normalized_vh, 0, 1)

                    normalized_s1 = np.stack([normalized_vv, normalized_vh], axis=-1)  # (H, W, 2)
                    norm_s1.create_dataset(month,
                                           data=normalized_s1,
                                           chunks=(chunk_size,chunk_size,normalized_s1.shape[-1]),
                                           compression="gzip",
                                           compression_opts=9)

        with h5py.File(S2_filename, 'r') as s2:
            with h5py.File(norm_S2_filename, 'w') as norm_s2:
                for month in tqdm(months, desc=f'Normalizing the {S2_filename}'):
                    norm_R = (s2[month][:, :, 0] - R_min)/(R_max - R_min)
                    norm_G = (s2[month][:, :, 1] - G_min)/(G_max - G_min)
                    norm_B = (s2[month][:, :, 2] - B_min)/(B_max - B_min)
                    norm_NIR = (s2[month][:, :, 3] - NIR_min)/(NIR_max - NIR_min)

                    norm_R = np.clip(norm_R, 0, 1)
                    norm_G = np.clip(norm_G, 0, 1)
                    norm_B = np.clip(norm_B, 0, 1)
                    norm_NIR = np.clip(norm_NIR, 0, 1)

                    normalized_s2 = np.stack([norm_R, norm_G, norm_B, norm_NIR], axis=-1)  # (H, W, 4)

                    norm_s2.create_dataset(month,
                                           data=normalized_s2,
                                           chunks=(chunk_size, chunk_size, normalized_s2.shape[-1]),
                                           compression="gzip",
                                           compression_opts=9)

if __name__ == '__main__':
    config = load_params()
    normalize_Sentinel(config)


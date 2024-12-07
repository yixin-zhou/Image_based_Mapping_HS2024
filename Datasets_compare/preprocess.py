import h5py
import numpy as np
from util.tools import load_params
from tqdm import tqdm


config = load_params()
month_list = config['month_list']
filenames = config['files']
patch_size = config['patch_size']
stride = config['stride']
# filenames = config['files']
total_channels = 8


def extract_patch(handles, month, row_start, col_start, patch_size=patch_size):
    s2 = handles['S2'][month][row_start: row_start+patch_size, col_start:col_start+patch_size, :]
    if np.any(np.all(s2 == 0., axis=-1)):
        return None

    s1 = handles['S1'][month][row_start: row_start+patch_size, col_start:col_start+patch_size, :]
    if np.isnan(s1).any():
        return None

    cloud = handles['cloud'][month][row_start: row_start+patch_size, col_start:col_start+patch_size, :]
    if np.any(cloud == 99):
        return None

    dw = handles['dw'][month][row_start: row_start+patch_size, col_start:col_start+patch_size, :]
    if np.any(np.isclose(dw, 9.0, atol=1e-6)):
        return None

    patch = np.concatenate([s2, s1, cloud, dw], axis=-1)
    if patch.shape[:2] != (patch_size, patch_size):
        return None
    return patch


for filename in filenames:
    handles = {'S2': h5py.File(f'data/{filename}_S2_norm.h5', 'r'),
               'S1': h5py.File(f'data/{filename}_S1_norm.h5', 'r'),
               'cloud': h5py.File(f'data/{filename}_CLOUD.h5', 'r'),
               'dw': h5py.File(f'data/{filename}_DW_new.h5', 'r')}

    # for key in handles.keys():
    #     print(handles[key]['Jan'].shape)
    h, w = handles['S1']['Jan'].shape[0], handles['S1']['Jan'].shape[1]

    with h5py.File(f'data/{filename}_chunks.h5', 'w') as f:
        max_patches_num = None
        dataset = f.create_dataset('patches',
                                   shape=(0, patch_size, patch_size, total_channels),
                                   maxshape=(max_patches_num, patch_size, patch_size, total_channels),
                                   chunks=(1, patch_size, patch_size, total_channels),
                                   dtype=np.float32,
                                   )

        patch_count = 0
        for month in tqdm(month_list, desc=f'Extracting Patches for {filename}'):
            for i in range(0, h, stride):
                for j in range(0, w, stride):
                    patch = extract_patch(handles=handles, month=month, row_start=i, col_start=j)
                    if patch is not None:
                        dataset.resize((patch_count + 1, patch_size, patch_size, total_channels))
                        dataset[patch_count] = patch
                        patch_count += 1

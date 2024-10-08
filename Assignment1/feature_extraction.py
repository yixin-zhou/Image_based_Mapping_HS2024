import numpy as np
import h5py
from tqdm import tqdm
import pandas as pd
from skimage.util.shape import view_as_windows

month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


def extract_neighbour_feature(train_slice, cloud_mask_slice):
    windows = view_as_windows(train_slice, (3, 3, 5))
    features_list = []

    for i in tqdm(range(windows.shape[0]), desc='Extracting features'):
        for j in range(windows.shape[1]):
            center = windows[i, j, 1, 1, :]
            neighbors = windows[i, j].reshape(-1, 5)

            feature = {
                'target_red': center[0],
                'target_green': center[1],
                'target_blue': center[2],
                'target_nir': center[3],
                'target_ndvi': center[4],
                'label': cloud_mask_slice[i + 1, j + 1],
                **{f'neighbor_{k}_red': neighbors[k, 0] for k in range(9)},
                **{f'neighbor_{k}_green': neighbors[k, 1] for k in range(9)},
                **{f'neighbor_{k}_blue': neighbors[k, 2] for k in range(9)},
                **{f'neighbor_{k}_nir': neighbors[k, 3] for k in range(9)},
                **{f'neighbor_{k}_ndvi': neighbors[k, 4] for k in range(9)}
            }
            features_list.append(feature)

    return features_list


def extract(train_tile, cloud_tile, rectangles, month, output_path):
    with h5py.File(train_tile, 'r') as train, h5py.File(cloud_tile, 'r') as cloud_mask:
        train_month = train[month]
        cloud_mask_month = cloud_mask[month]
        assert train_month.shape == cloud_mask_month.shape, f"The shape of train tile array and the corresponding cloud label in {month} is different"

        row_start, col_start, row_end, col_end = rectangles[month]

        train_slice = train_month[row_start:row_end + 1, col_start:col_end + 1, :]
        cloud_mask_slice = cloud_mask_month[row_start:row_end + 1, col_start:col_end + 1]

        features_list = extract_neighbour_feature(train_slice, cloud_mask_slice)

    df = pd.DataFrame(features_list)
    df.to_excel(output_path, index=False)



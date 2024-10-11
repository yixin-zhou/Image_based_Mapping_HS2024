import numpy as np
import h5py
from tqdm import tqdm
import pandas as pd
from skimage.util.shape import view_as_windows
from scipy.stats import entropy

def extract_statistics(neighbors):
    mean_values = np.mean(neighbors, axis=0)
    std_values = np.std(neighbors, axis=0)
    entropy_values = entropy(neighbors.T)
    return mean_values, std_values, entropy_values


def extract_neighbour_feature(train_slice, cloud_mask_slice, training_coords):
    windows = view_as_windows(train_slice, (3, 3, 4))
    features_list = []

    win_size = windows[0].shape

    for (i, j) in tqdm(training_coords, desc='Extracting features'):
        center = windows[i, j, 1, 1, :]
        neighbors = windows[i, j].reshape(-1, 4)

        mean_values, std_values, entropy_values = extract_statistics(neighbors)

        feature = {
            'i': i,
            'j': j,
            'red': center[0],
            'green': center[1],
            'blue': center[2],
            'nir': center[3],
            'mean_red': mean_values[0],
            'std_red': std_values[0],
            'entropy_red': entropy_values[0],
            'mean_green': mean_values[1],
            'std_green': std_values[1],
            'entropy_green': entropy_values[1],
            'mean_blue': mean_values[2],
            'std_blue': std_values[2],
            'entropy_blue': entropy_values[2],
            'mean_nir': mean_values[3],
            'std_nir': std_values[3],
            'entropy_nir': entropy_values[3],
            'label': cloud_mask_slice[i + 1, j + 1]
        }
        features_list.append(feature)

    return features_list


def extract(train_tile, cloud_tile, training_set, month, output_path):
    with h5py.File(train_tile, 'r') as train, h5py.File(cloud_tile, 'r') as cloud_mask:
        train_month = train[month][:]
        cloud_mask_month = cloud_mask[month]

        training_coords = np.column_stack(np.where(training_set))

        features_list = extract_neighbour_feature(train_month, cloud_mask_month, training_coords)

    df = pd.DataFrame(features_list)
    df.to_excel(output_path, index=False)


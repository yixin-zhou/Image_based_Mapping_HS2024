import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.stats import entropy


def check_normalized_data(train_filepath, cloud_filepath, month_list):
    train_tile = h5py.File(train_filepath)
    cloud_mask = h5py.File(cloud_filepath)
    base_train_shape = train_tile[month_list[0]].shape
    base_cloud_shape = cloud_mask[month_list[0]].shape
    assert base_cloud_shape[:2] == base_train_shape[
                                   :2], "The shape of train tiles and its corresponding cloud mask is different."

    for month in month_list:
        train_shape = train_tile[month].shape
        cloud_shape = cloud_mask[month].shape
        assert cloud_shape[:2] == train_shape[
                                  :2], f"The shape of train tiles and its corresponding cloud mask on {month} is different."
        if train_shape != base_train_shape or cloud_shape != base_cloud_shape:
            return False
    return True


def select_valid_area(train_filepath, month_list, output_filepath, invalid=0):
    filename = os.path.split(train_filepath)[-1]
    with h5py.File(train_filepath, 'r') as train_tiles, h5py.File(output_filepath, 'w') as valid_area:
        for month in tqdm(month_list, desc=f'filtering the valid area of {filename} from Jan to Dec: '):
            train_month = train_tiles[month][()]
            bool_array = np.all(train_month == invalid, axis=-1)
            bool_array = ~bool_array
            valid_area.create_dataset(month, data=bool_array, compression="gzip", compression_opts=9)
    tqdm.write(f'The valid area mask of {filename} has been successfully written to {output_filepath}.')


def classify_pixel(values):
    has_2_or_99 = np.isin(values, [2, 99]).any(axis=-1)
    all_zeros = np.all(values == 0, axis=-1)
    all_ones = np.all(values == 1, axis=-1)
    mixed_ones_zeros = np.logical_and(np.any(values == 1, axis=-1), np.any(values == 0, axis=-1))

    pixel_type_arr = np.zeros_like(has_2_or_99, dtype=np.int8)

    pixel_type_arr[has_2_or_99] = 4
    pixel_type_arr[all_zeros] = 1
    pixel_type_arr[all_ones] = 2
    pixel_type_arr[mixed_ones_zeros] = 3

    return pixel_type_arr


def print_scores(scores):
    # print("Recall scores:", scores['test_recall_macro'])
    print("Average Recall:", scores['test_recall_macro'].mean())

    # print("Precision scores:", scores['test_precision_macro'])
    print("Average Precision:", scores['test_precision_macro'].mean())

    # print("F1 scores:", scores['test_f1_macro'])
    print("Average F1-score:", scores['test_f1_macro'].mean())


def npy2h5(npy_files, h5outputpath, keys):
    with h5py.File(h5outputpath, 'w') as f:
        for npy_file, key in tqdm(zip(npy_files, keys), desc='writing predicted mask into h5 file'):
            array = np.load(npy_file)
            f.create_dataset(key, data=array, compression="gzip", compression_opts=9)
    print(f'All the npy files are compressed into {h5outputpath}')














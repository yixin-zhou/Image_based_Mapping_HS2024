import numpy as np
import h5py
from util.features import extract
from util.visualization import visualize_training_set
from tqdm import tqdm
np.random.seed(42)

month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']


def interset_valid_area(valid_area_h5_filepath, month_list=month_list):
    with h5py.File(valid_area_h5_filepath, 'r') as file:
        valid_area = file[month_list[0]][()]
        for month in month_list[1:]:
            month_array = file[month][()]
            valid_area = np.logical_and(valid_area, month_array)

        return valid_area


def generate_training_set(valid_area_arr, pixel_type_arr, size=200):
    assert valid_area_arr.shape == pixel_type_arr.shape, "The shape of two input arrays is different."
    training_set = np.zeros_like(valid_area_arr, dtype=bool)

    indices_type1 = np.where((pixel_type_arr == 1) & valid_area_arr)
    selected_indices_type1 = np.random.choice(len(indices_type1[0]), size=size, replace=False)
    indices_type1_selected_rows = indices_type1[0][selected_indices_type1]
    indices_type1_selected_cols = indices_type1[1][selected_indices_type1]

    indices_type3 = np.where((pixel_type_arr == 3) & valid_area_arr)
    selected_indices_type3 = np.random.choice(len(indices_type3[0]), size=size, replace=False)
    indices_type3_selected_rows = indices_type3[0][selected_indices_type3]
    indices_type3_selected_cols = indices_type3[1][selected_indices_type3]

    training_set[indices_type1_selected_rows, indices_type1_selected_cols] = True
    training_set[indices_type3_selected_rows, indices_type3_selected_cols] = True

    return training_set


# for num in range(1,4):
#     valid_area = interset_valid_area(f'data/valid_area_mask/train{num}_S2_valid_area.h5')
#     pixel_type = np.load(f'data/pixel_type/pixel_type_train{num}.npz')['pixel_type']
#     training_set = generate_training_set(valid_area, pixel_type)
#
#     np.save(f'data/training_set/training_set{num}.npy', training_set)
#
#     print(f'The training set of train{num}_S2 has been saved to data/training_set/training_set{num}.npy')
#
#     with h5py.File(f'data/data_normalized/train{num}_S2_normalized.h5', 'r') as file:
#         background = file['Apr']
#         visualize_training_set(background, training_set, title=f'Distribution of training sets on train{num}')

training_set=np.load('data/training_set/training_set1.npy')

for month in month_list:
    extract(train_tile='data/data_normalized/train1_S2_normalized.h5',
            cloud_tile='data/raw/train1_CLOUD.h5',
            training_set=training_set,
            month=month,
            output_path=f'data/train_csv/train1/train1_{month}.csv')








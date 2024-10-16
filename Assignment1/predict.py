import h5py
import numpy as np
import joblib
from tqdm import tqdm
import pandas as pd
from util.tools import npy2h5
import os
import torch
import torch.nn.functional as F


month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
model = joblib.load('result/rf_best_without_neighbor.joblib')

# feature_order = [
#     'red', 'green', 'blue', 'nir', 'mean_red', 'mean_red', 'std_red', 'mean_blue', 'std_blue', 'mean_green',
#     'std_green', 'mean_nir', 'std_nir', 'ndvi'
# ]
#
# for month in month_list:
#     with h5py.File(f'data/data_normalized/test_S2_normalized.h5', 'r') as file:
#         array = file[month][:]
#
#     result = np.zeros((array.shape[0], array.shape[1]), dtype=int)
#
#     red = array[:, :, 0]
#     green = array[:, :, 1]
#     blue = array[:, :, 2]
#     nir = array[:, :, 3]
#
#     ndvi = (nir - red) / (nir + red + 1e-6)
#
#     features = np.stack([red, green, blue, nir, ndvi], axis=-1)
#
#     features_reshaped = features.reshape(-1, features.shape[-1])
#     features_df = pd.DataFrame(features_reshaped, columns=feature_order)
#
#     batch_size = 200000
#
#     for i in tqdm(range(0, features_df.shape[0], batch_size), desc=f'Batch Predicting for {month}'):
#         batch_features = features_df.iloc[i:i + batch_size]
#
#         batch_predictions = model.predict(batch_features)
#
#         for idx, prediction in enumerate(batch_predictions):
#             row = (i + idx) // array.shape[1]
#             col = (i + idx) % array.shape[1]
#             result[row, col] = prediction
#
#     np.save(f'result/predict_cloud_mask/test/test_predict_neighbor_{month}.npy', result)

root_path = 'result/predict_cloud_mask/test'
file_list = [f for f in os.listdir(root_path) if f.endswith('.npy')]

def sort_by_month(filename):
    month = filename.split('_')[3].split('.')[0]
    return month_list.index(month)

sorted_file_list = sorted(file_list, key=sort_by_month)
sorted_full_path_list = [os.path.join(root_path, f) for f in sorted_file_list]

npy2h5(npy_files=sorted_full_path_list, keys=month_list, h5outputpath=os.path.join(root_path, 'test_predict_neighbor.h5'))

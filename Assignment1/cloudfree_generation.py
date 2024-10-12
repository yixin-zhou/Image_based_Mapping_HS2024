import h5py
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
# filepath_list = ['/scratch2/IBM_Group3/data/train1_S2.h5', '/scratch2/IBM_Group3/data/train2_S2.h5', '/scratch2/IBM_Group3/data/train3_S2.h5']

def cloudfree_greneration(filepath_list, cloudmask_filepath):
    '''
    Generate cloudfree data from the given data and cloudmask data taking the mean of the RGBN time series data
    :param filepath_list: list of filepaths of the RGBN data
    :param cloudmask_filepath: filepath of the cloudmask data
    :return: None
    '''
    for filepath in filepath_list:
        cloudmask_path = os.path.join(cloudmask_filepath, os.path.basename(filepath).replace('.h5', '_cloudmask.h5')) ##
        
        # get the cloudfree RGBN data
        with h5py.File(filepath, 'r') as file:
            all_RGBN = []
            for index, month in enumerate(tqdm(month_list, desc=f"Processing months for {filepath}")):
                slice_RGBN = file[month][()]
                all_RGBN.append(slice_RGBN)
                slice_RGBN = None
            cloudless_RGBN = np.mean(all_RGBN, axis=0).astype(np.uint8)

        with h5py.File(cloudmask_path, 'r') as cloudmask:
            cloudfree_path = os.path.join(cloudmask_filepath, os.path.basename(filepath).replace('.h5', '_cloudfree.h5')) ###
            with h5py.File(cloudfree_path, 'w') as cloudfree:

                for index, month in enumerate(tqdm(month_list, desc=f"Processing months for {cloudmask_path}")):
                    slice_cloudmask = cloudmask[month][()]
                    # find cloud pixels
                    cloud_pixels = np.where(slice_cloudmask == 1)
                    slice_RGBN = all_RGBN[index]
                    # replace cloud pixels with cloudfree pixels
                    slice_RGBN[cloud_pixels] = cloudless_RGBN[cloud_pixels]
                    cloudfree.create_dataset(month, data=slice_RGBN, dtype='uint8', compression="gzip", compression_opts=5)
                    print(f"Cloud free data for {month} has been saved")
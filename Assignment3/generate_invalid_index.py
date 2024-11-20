import h5py
import numpy as np
from util.tools import load_params
from tqdm import tqdm
import json

def selection_criteria(input_patch, in_channels=8):
    assert input_patch.shape[-1] == in_channels, f"The channels of inout patch should be {in_channels}."
    rgbnir = input_patch[:, :, :4]
    sar = input_patch[:, :, 4:6]
    cloud = input_patch[:, :, 6]
    dw = input_patch[:, :, 7]

    # Ensure no np.nan values in the input_patch
    if np.isnan(input_patch).any():
        return False

    # Ensure no [0., 0., 0., 0.] in any position of RGBNIR
    if np.any(np.all(rgbnir == 0., axis=-1)):
        return False
    # Ensure the cloud array does not contain the value 99
    if np.any(cloud == 99):
        return False
    # Ensure the dw array does not contain the value 9.0
    if np.any(np.isclose(dw, 9.0, atol=1e-6)):
        return False
    # If all conditions are satisfied, return True
    return True


if __name__ == '__main__':
    month_list = load_params()['month_list']
    patch_size = load_params()['patch_size']
    stride = load_params()['stride']

    filenames = ['data/train1_validation.h5','data/train2_validation.h5','data/train3_validation.h5',
                 'data/train1_train.h5','data/train2_train.h5','data/train3_train.h5']

    converted_filenames = [
        f"data/{filename.split('/')[-1].replace('.h5', '')}_invalid_indices.json"
        for filename in filenames
    ]

    for filename,output_file in zip(filenames, converted_filenames):
        all_invalid_indices = {}
        with h5py.File(filename, 'r') as file:
            for month in tqdm(month_list, desc=f'extracting the invalid indices of {filename}'):
                invalid_indices = []
                data = file['Jan'][...]  # Load the entire month's data
                height, width = data.shape[:2]
                num_patches_x = (width - patch_size) // stride + 1
                num_patches_y = (height - patch_size) // stride + 1

                # Iterate over all patches
                for row in range(num_patches_y):
                    for col in range(num_patches_x):
                        patch_idx = row * num_patches_x + col
                        patch = data[
                                row * stride:row * stride + patch_size,
                                col * stride:col * stride + patch_size,
                                :
                                ]
                        if not selection_criteria(patch):
                            invalid_indices.append(patch_idx)

                all_invalid_indices[month] = invalid_indices

        with open(output_file, "w") as file:
            json.dump(all_invalid_indices, file, indent=4)

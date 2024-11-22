from gitdb.fun import chunk_size

from util.dw_type import DynamicWorldLabels
from util.tools import load_params
import h5py
import numpy as np
import os
from tqdm import tqdm
from util.visualization import visualize_true_color, visualize_dw_type, visualize_1darray, visualize_cloud_mask, \
    visualize_all, visualize_bool_mask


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
                                           chunks=(chunk_size, chunk_size, normalized_s1.shape[-1]),
                                           compression="gzip",
                                           compression_opts=9)

        with h5py.File(S2_filename, 'r') as s2:
            with h5py.File(norm_S2_filename, 'w') as norm_s2:
                for month in tqdm(months, desc=f'Normalizing the {S2_filename}'):
                    norm_R = (s2[month][:, :, 0] - R_min) / (R_max - R_min)
                    norm_G = (s2[month][:, :, 1] - G_min) / (G_max - G_min)
                    norm_B = (s2[month][:, :, 2] - B_min) / (B_max - B_min)
                    norm_NIR = (s2[month][:, :, 3] - NIR_min) / (NIR_max - NIR_min)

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


def generate_valid_mask_by_Sentinel2(config, reference_month='Jan'):
    files = config['files']
    chunk_size = config['hdf5_chunk_size']
    for file in tqdm(files):
        s2_filepath = os.path.join('data', f'{file}_S2.h5')
        with h5py.File(s2_filepath, 'r') as s2:
            bool_mask = ~np.all(s2[reference_month][...] == 0, axis=-1)
            mask_filepath = os.path.join('data', f'{file}_valid_mask.h5')
            with h5py.File(mask_filepath, 'w') as valid_mask:
                valid_mask.create_dataset('valid_mask',
                                          data=bool_mask,
                                          chunks=(chunk_size, chunk_size),
                                          compression="gzip",
                                          compression_opts=9)


def apply_valid_mask(rgbnir, sar, cloud, label, valid_area):
    valid_area = valid_area[...]
    valid_mask_rgbnir = valid_area[..., None]
    valid_mask_sar = valid_area[..., None]
    valid_mask_cloud = valid_area[..., None]
    valid_area_dw = valid_area[..., None]

    rgbnir = np.where(valid_mask_rgbnir, rgbnir, np.nan)
    sar = np.where(valid_mask_sar, sar, np.nan)
    cloud = np.where(valid_mask_cloud, cloud, np.nan)
    label = np.where(valid_area_dw, label, np.nan)

    return rgbnir, sar, cloud, label


def split_merge_hdf5(config):
    files = config['files']
    month_list = config['month_list']
    chunk_size = config['hdf5_chunk_size']
    handles = {f: {'rgbnir': h5py.File(f'data/{f}_S2_norm.h5'),
                   'sar': h5py.File(f'data/{f}_S1_norm.h5'),
                   'cloud': h5py.File(f'data/{f}_CLOUD.h5'),
                   'dw': h5py.File(f'data/{f}_DW.h5'),
                   'valid_mask': h5py.File(f'data/{f}_valid_mask.h5')} for f in files}

    # Split train1 into training and validation
    # valid_area = handles['train1']['valid_mask']['valid_mask']
    # with h5py.File('data/train1_validation.h5', 'w') as val, h5py.File('data/train1_train.h5', 'w') as train:
    #     for month in tqdm(month_list, desc='processing the data of train1'):
    #         rgbnir = handles['train1']['rgbnir'][month]
    #         sar = handles['train1']['sar'][month]
    #         cloud = handles['train1']['cloud'][month]
    #         label = handles['train1']['dw'][month]
    #
    #         rgbnir, sar, cloud, label = apply_valid_mask(rgbnir, sar, cloud, label, valid_area)
    #
    #         validation_rgbnir = rgbnir[:, int(3 * rgbnir.shape[1] / 4):, :]
    #         validation_sar = sar[:, int(3 * rgbnir.shape[1] / 4):, :]
    #         validation_cloud = cloud[:, int(3 * rgbnir.shape[1] / 4):, :]
    #         validation_label = label[:, int(3 * rgbnir.shape[1] / 4):, :]
    #
    #         train_rgbnir = rgbnir[:, :int(3 * rgbnir.shape[1] / 4), :]
    #         train_sar = sar[:, :int(3 * rgbnir.shape[1] / 4), :]
    #         train_cloud = cloud[:, :int(3 * rgbnir.shape[1] / 4), :]
    #         train_label = label[:, :int(3 * rgbnir.shape[1] / 4), :]
    #
    #         all_data_train = np.concatenate([train_rgbnir, train_sar, train_cloud, train_label], axis=-1)
    #         all_data_validation = np.concatenate(
    #             [validation_rgbnir, validation_sar, validation_cloud, validation_label],
    #             axis=-1)
    #         val.create_dataset(month,
    #                            data=all_data_validation,
    #                            chunks=(chunk_size, chunk_size, all_data_validation.shape[-1]),
    #                            compression="gzip",
    #                            compression_opts=9
    #                            )
    #
    #         train.create_dataset(month,
    #                              data=all_data_train,
    #                              chunks=(chunk_size, chunk_size, all_data_train.shape[-1]),
    #                              compression="gzip",
    #                              compression_opts=9
    #                              )
    #     print("train1 has been split into data/train1_train.h5 and data/train1_validation.h5")
    #
    # # Split train2 and 3 into training and validation
    # for i in [2, 3]:
    #     valid_area = handles[f'train{i}']['valid_mask']['valid_mask']
    #     with h5py.File(f'data/train{i}_validation.h5', 'w') as val, h5py.File(f'data/train{i}_train.h5', 'w') as train:
    #         for month in tqdm(month_list, desc=f'processing the data of train{i}'):
    #             rgbnir = handles[f'train{i}']['rgbnir'][month]
    #             sar = handles[f'train{i}']['sar'][month]
    #             cloud = handles[f'train{i}']['cloud'][month]
    #             label = handles[f'train{i}']['dw'][month]
    #
    #             rgbnir, sar, cloud, label = apply_valid_mask(rgbnir, sar, cloud, label, valid_area)
    #
    #             validation_rgbnir = rgbnir[int(3 * rgbnir.shape[0] / 4):, :, :]
    #             validation_sar = sar[int(3 * rgbnir.shape[0] / 4):, :, :]
    #             validation_label = label[int(3 * rgbnir.shape[0] / 4):, :, :]
    #             validation_cloud = cloud[int(3 * rgbnir.shape[0] / 4):, :, :]
    #
    #             train_rgbnir = rgbnir[:int(3 * rgbnir.shape[0] / 4), :, :]
    #             train_sar = sar[:int(3 * rgbnir.shape[0] / 4), :, :]
    #             train_label = label[:int(3 * rgbnir.shape[0] / 4), :, :]
    #             train_cloud = cloud[:int(3 * rgbnir.shape[0] / 4), :, :]
    #
    #             all_data_train = np.concatenate(
    #                 [train_rgbnir, train_sar, train_cloud, train_label],
    #                 axis=-1)
    #             all_data_validation = np.concatenate(
    #                 [validation_rgbnir, validation_sar, validation_cloud, validation_label],
    #                 axis=-1)
    #
    #             val.create_dataset(month,
    #                                data=all_data_validation,
    #                                chunks=(chunk_size, chunk_size, all_data_validation.shape[-1]),
    #                                compression="gzip",
    #                                compression_opts=9
    #                                )
    #
    #             train.create_dataset(month,
    #                                  data=all_data_train,
    #                                  chunks=(chunk_size, chunk_size, all_data_train.shape[-1]),
    #                                  compression="gzip",
    #                                  compression_opts=9
    #                                  )
    #
    #     print(f"train{i} has been split into data/train{i}_train.h5 and data/train{i}_validation.h5")

    # Merge the test data
    valid_area = handles['test']['valid_mask']['valid_mask']
    with h5py.File(f'data/test_merged.h5', 'w') as test_merged:
        for month in tqdm(month_list):
            rgbnir = handles['test']['rgbnir'][month]
            sar = handles['test']['sar'][month]
            cloud = handles['test']['cloud'][month]
            label = handles['test']['dw'][month]

            rgbnir, sar, cloud, label = apply_valid_mask(rgbnir, sar, cloud, label, valid_area)

            all_data = np.concatenate(
                [rgbnir, sar, cloud, label],
                axis=-1)

            test_merged.create_dataset(month,
                               data=all_data,
                               chunks=(chunk_size, chunk_size, all_data.shape[-1]),
                               compression="gzip",
                               compression_opts=9
                               )

    print("test been merged into data/test_merged.h5")




if __name__ == '__main__':
    config = load_params()
    # normalize_Sentinel(config)
    # generate_valid_mask_by_Sentinel2(config)
    split_merge_hdf5(config)

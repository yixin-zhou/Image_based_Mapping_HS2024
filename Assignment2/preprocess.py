import h5py
import os
import dask.array as da
import numpy as np
from util.tool import bilinear_interpolate_nan

SAR_path = 'data/S1'
files = ['train1', 'train2', 'train3', 'test']
SAR_filelist = ['train1_S1.h5', 'train2_S1.h5', 'train3_S1.h5', 'test_S1.h5']
month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

patch_size = 128
stride = 64
HDF5_CHUNK = 64


def save_hdf5_file(savepath, rgbnir, sar, label, hdf5_chunk=HDF5_CHUNK, compression_opts=9):
    with h5py.File(savepath, 'w') as file:
        file.create_dataset('S2',
                            data=rgbnir,
                            chunks=(hdf5_chunk, hdf5_chunk, rgbnir.shape[-1]),
                            compression="gzip",
                            compression_opts=compression_opts)
        file.create_dataset('S1',
                            data=sar,
                            chunks=(hdf5_chunk, hdf5_chunk, sar.shape[-1]),
                            compression="gzip",
                            compression_opts=compression_opts)
        file.create_dataset('CH',
                            data=label,
                            chunks=(hdf5_chunk, hdf5_chunk, label.shape[-1]),
                            compression="gzip",
                            compression_opts=compression_opts)


def generate_yearly_composite_s1():
    handles = {fname: h5py.File(os.path.join(SAR_path, fname), 'r') for fname in SAR_filelist}
    for fname in SAR_filelist:
        file_path = os.path.join(SAR_path, fname)
        with h5py.File(file_path, 'r') as handle:
            monthly_data = [da.from_array(handle[month][:, :, :2], chunks=(1000, 1000, 2)) for month in month_list]

            annual_data_stack = da.stack(monthly_data, axis=-1)

            annual_data = da.nanmedian(annual_data_stack, axis=-1)

            savefile = os.path.join(SAR_path, f'{os.path.splitext(os.path.basename(fname))[0]}_yearly.h5')
            da.to_hdf5(savefile, {'/yearly': annual_data}, compression="gzip", compression_opts=9)

            print(f'The annual composite SAR data has been saved to {savefile}')


def split_merge_hdf5():
    handles = {f: {'rgbnir': h5py.File(f'data/S2/{f}_S2_cloudfree.h5'),
                   'sar': h5py.File(f'data/S1/{f}_S1_yearly_interpolate.h5'),
                   'CH': h5py.File(f'data/CH/{f}_CH.h5')} for f in files}
    for name, handle in handles.items():
        assert handle['rgbnir']['cloudfree'].shape[:2] == handle['sar']['yearly'].shape[:2] == handle['CH']['CH'].shape[
                                                                                               :2], "The width and height of Sentinel-1, Sentinel-2 and Canopy height data is different."

    # Split train1 into training and validation
    rgbnir = handles['train1']['rgbnir']['cloudfree']
    sar = handles['train1']['sar']['yearly']
    label = handles['train1']['CH']['CH']

    validation_rgbnir = rgbnir[:, int(3 * rgbnir.shape[1] / 4):, :]
    validation_sar = sar[:, int(3 * rgbnir.shape[1] / 4):, :]
    validation_label = label[:, int(3 * rgbnir.shape[1] / 4):, :]

    train_rgbnir = rgbnir[:, :int(3 * rgbnir.shape[1] / 4), :]
    train_sar = sar[:, :int(3 * rgbnir.shape[1] / 4), :]
    train_label = label[:, :int(3 * rgbnir.shape[1] / 4), :]

    save_hdf5_file('data/train1_validation.h5', validation_rgbnir, validation_sar, validation_label)
    save_hdf5_file('data/train1_train.h5', train_rgbnir, train_sar, train_label)
    print("train1 has been split into data/train1_train.h5 and data/train1_validation.h5")

    # Split train2 and 3 into training and validation
    for i in [2, 3]:
        rgbnir = handles[f'train{i}']['rgbnir']['cloudfree']
        sar = handles[f'train{i}']['sar']['yearly']
        label = handles[f'train{i}']['CH']['CH']

        validation_rgbnir = rgbnir[int(3 * rgbnir.shape[0] / 4):, :, :]
        validation_sar = sar[int(3 * rgbnir.shape[0] / 4):, :, :]
        validation_label = label[int(3 * rgbnir.shape[0] / 4):, :, :]

        train_rgbnir = rgbnir[:int(3 * rgbnir.shape[0] / 4), :, :]
        train_sar = sar[:int(3 * rgbnir.shape[0] / 4), :, :]
        train_label = label[:int(3 * rgbnir.shape[0] / 4), :, :]

        save_hdf5_file(f'data/train{i}_validation.h5', validation_rgbnir, validation_sar, validation_label)
        save_hdf5_file(f'data/train{i}_train.h5', train_rgbnir, train_sar, train_label)

        print(f"train{i} has been split into data/train{i}_train.h5 and data/train{i}_validation.h5")

    # Merge the test data
    rgbnir = handles['test']['rgbnir']['cloudfree']
    sar = handles['test']['sar']['yearly']
    label = handles['test']['CH']['CH']

    save_hdf5_file('data/test.h5', rgbnir, sar, label)
    print("test been split into data/train1_train.h5 and data/train1_validation.h5")


def interpolate_SAR_nan(SAR_filepath, output_path):
    with h5py.File(SAR_filepath, 'r') as file:
        VV = file['yearly'][:, :, 0]
        VH = file['yearly'][:, :, 1]
        filter_VV = bilinear_interpolate_nan(VV)
        filter_VH = bilinear_interpolate_nan(VH)

        filter_VV = np.expand_dims(filter_VV, axis=-1)
        filter_VH = np.expand_dims(filter_VH, axis=-1)
        SAR = np.concatenate([filter_VV, filter_VH], axis=-1)

    with h5py.File(output_path, 'w') as f:
        f.create_dataset('yearly', data=SAR, compression="gzip", compression_opts=9)
    print(f'The interpolated yearly-composite SAR data has been saved to {output_path}')


def interpolate_SAR_files():
    for file in files:
        SAR_filename = f'data/S1/{file}_S1_yearly.h5'
        output_path = f'data/S1/{file}_S1_yearly_interpolate.h5'
        interpolate_SAR_nan(SAR_filename, output_path)


def calculate_SAR_stat():
    vv_values = []
    vh_values = []

    for file in files:
        filepath = f'data/S1/{file}_S1_yearly.h5'
        with h5py.File(filepath, 'r') as f:
            sar_array = f['yearly'][:]
            vv_values.append(sar_array[:, :, 0].flatten())
            vh_values.append(sar_array[:, :, 1].flatten())

    vv_values = np.concatenate(vv_values)
    vh_values = np.concatenate(vh_values)

    vv_mean, vv_std = np.nanmean(vv_values), np.nanstd(vv_values)
    vh_mean, vh_std = np.nanmean(vh_values), np.nanstd(vh_values)

    print(f"Global VV_mean={vv_mean}, VV_std={vv_std}, VH_mean={vh_mean}, VH_std={vh_std}")
    return (vv_mean, vh_mean), (vv_std, vh_std)

def main():
    generate_yearly_composite_s1()
    calculate_SAR_stat()
    interpolate_SAR_files()
    split_merge_hdf5()


main()

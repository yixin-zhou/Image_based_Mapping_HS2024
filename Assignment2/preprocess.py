import h5py
import os
import dask.array as da

SAR_path = 'data/S1'
SAR_filelist = ['train1_S1.h5', 'train2_S1.h5', 'train3_S1.h5', 'test_S1.h5']
month_list = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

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
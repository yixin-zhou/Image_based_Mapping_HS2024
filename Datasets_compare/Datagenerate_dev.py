import h5py
import numpy as np

def load_month_data_chunked(f, month_key, chunk_start, chunk_size, shape):
    try:
        data = f[month_key][chunk_start:chunk_start + chunk_size, :, :]  # shape: (chunk_size, width, channels)
        
        if np.isnan(data).any():
            print(f"NaN detected in {month_key} chunk rows {chunk_start}-{chunk_start + chunk_size}, skipping.")
            return None
        
        return data
    except Exception as e:
        print(f"Error loading data for {month_key} chunk: {e}")
        return None

def create_separate_4d_datasets_chunked(input_filenames, output_file, chunk_size=500):
    try:
        height, width, channels = (11161, 11160, 8)

        with h5py.File(output_file, 'w') as out_f:
            all_data_ds = out_f.create_dataset('all_data', shape=(height, width, channels, 12),
                                               dtype='f4', compression='gzip')

            for month in range(12): 
                month_key = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][month]
                print(f"Processing month {month_key}...")

                month_data = np.zeros((height, width, channels), dtype='f4')

                for chunk_start in range(0, height, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, height)

                    chunk_data_list = []
                    for filename in input_filenames:
                        with h5py.File(filename, 'r') as f:
                            month_data_chunk = load_month_data_chunked(f, month_key, chunk_start, chunk_size, (height, width, channels))
                            if month_data_chunk is not None:
                                chunk_data_list.append(month_data_chunk)

                    if chunk_data_list:
                        chunk_data_combined = np.concatenate(chunk_data_list, axis=-1)  # shape: (chunk_size, width, 8)
                        month_data[chunk_start:chunk_end, :, :] = chunk_data_combined 

                all_data_ds[:, :, :, month] = month_data
                print(f"  Data for month {month_key} stored.")

        print(f"Combined data saved to {output_file}.")
    
    except Exception as e:
        print(f"Error processing files: {e}")

input_filenames = [
    '/scratch/2024/Datacheck/train1_CLOUD.h5', 
    '/scratch/2024/Datacheck/train1_DW.h5', 
    '/scratch/2024/Datacheck/train1_S1_norm.h5',
    '/scratch/2024/Datacheck/train1_S2_norm.h5'
]
output_file = '/scratch/2024/Datacheck/combined_file_chunked.h5'

create_separate_4d_datasets_chunked(input_filenames, output_file)
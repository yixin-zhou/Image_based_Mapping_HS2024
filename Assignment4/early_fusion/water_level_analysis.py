import h5py
import numpy as np
import matplotlib.pyplot as plt

def count_valid_water_pixels(data, valid_mask, water_label=0):
    """
    Count the number of water pixels (label = 0) for each month, 
    restricted to valid areas defined by the valid_mask.
    """
    water_pixel_counts = {}
    for month, month_data in data.items():
        # Restrict counting to valid areas
        water_pixel_counts[month] = np.sum((month_data == water_label) & (valid_mask == 1))
    return water_pixel_counts

file_paths = {
    'n=3': "/scratch/2024/Assignment-4/Water Level Analysis/EarlyFusion_CNN_3_predicted_DW.h5", 
    'n=5': "/scratch/2024/Assignment-4/Water Level Analysis/EarlyFusion_CNN_5_predicted_DW.h5"
}
valid_mask_path = "/scratch/2024/Assignment-4/Water Level Analysis/test_valid_mask.h5"

with h5py.File(valid_mask_path, 'r') as mask_file:
    valid_mask = mask_file['valid_mask'][...]

water_pixel_counts_all = {}
for label, file_path in file_paths.items():
    with h5py.File(file_path, 'r') as h5_file:
        month_data = {month: h5_file[month][...] for month in h5_file.keys()}
        water_pixel_counts_all[label] = count_valid_water_pixels(month_data, valid_mask, water_label=0)

month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

plot_data = {
    label: [counts[month] for month in month_order] 
    for label, counts in water_pixel_counts_all.items()
}

plt.figure(figsize=(10, 5))
colors = ['blue', 'orange']
for (label, values), color in zip(plot_data.items(), colors):
    plt.plot(month_order, values, marker='o', linestyle='-', color=color, label=label)

plt.title('Monthly Variation in Water Pixels')
plt.xlabel('Month')
plt.ylabel('Number of Water Pixels')
plt.legend(title="Fusion Type")
plt.grid()
plt.tight_layout()
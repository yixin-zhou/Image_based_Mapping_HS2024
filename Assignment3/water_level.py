import h5py
import numpy as np
import matplotlib.pyplot as plt

def extract_valid_predictions(predictions, valid_area):
    """
    Apply the valid area mask to the predictions.
    Returns a masked version of predictions where only valid areas are retained.
    """
    valid_area_expanded = np.expand_dims(valid_area, axis=1)  # Add a month dimension
    return predictions * valid_area_expanded  # Mask invalid areas (False -> 0)

def count_water_pixels(predictions, water_label=0):
    """
    Count the number of water pixels in the valid area for each month.
    """
    num_months = predictions.shape[:2]
    water_pixel_counts = np.zeros(num_months)

    for month in range(num_months):
        water_pixel_counts[month] = np.sum(predictions[:, month] == water_label)

    return water_pixel_counts

lulc_file_path = "/scratch/IBM_Group3/Assignment3/Assignment3Gitlab/DeepSegNet_predicted_DW.h5"
valid_area_file_path = "/scratch/IBM_Group3/Assignment3/Dataprocessed/data/test_valid_mask.h5"

with h5py.File(lulc_file_path, 'r') as lulc_file, h5py.File(valid_area_file_path, 'r') as valid_area_file:
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    predictions = np.stack([lulc_file[month][...] for month in month_names], axis=1)
    
    valid_area = valid_area_file['valid_mask'][...]

masked_predictions = extract_valid_predictions(predictions, valid_area)

water_pixel_counts = count_water_pixels(masked_predictions, water_label=0)

plt.figure(figsize=(10, 5))
plt.plot(month_names, water_pixel_counts, marker='o', linestyle='-', color='blue', label='Water Pixels')
plt.title('Monthly Variation in Water Pixels')
plt.xlabel('Month')
plt.ylabel('Number of Water Pixels')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()
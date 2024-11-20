import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy.ndimage import label

def calculate_water_percentage(predictions, water_class_label=0):
    """
    Calculate water coverage percentage for each tile and month.
    Excludes isolated pixels using connected component labeling.
    """
    num_tiles, num_months = predictions.shape[:2]
    water_coverage = np.zeros((num_tiles, num_months))

    for tile in range(num_tiles):
        for month in range(num_months):

            current_predictions = predictions[tile, month]

            valid_pixels = np.count_nonzero(current_predictions >= 0) 

            water_mask = (current_predictions == water_class_label)
            labeled_array = label(water_mask)
            
            # Retain clusters with more than 5 pixels
            large_water_mask = np.isin(labeled_array, np.where(np.bincount(labeled_array.ravel())[1:] >= 5)[0] + 1)

            water_pixels = np.sum(large_water_mask)

            water_coverage[tile, month] = (water_pixels / valid_pixels) * 100 if valid_pixels > 0 else 0

    return water_coverage

def load_predictions(h5_file_path):
    with h5py.File(h5_file_path, 'r') as f:
        predictions = f['predictions'][:]  # Replace 'predictions'
    return predictions

h5_file_path = "predictions_file.h5"  # Replace this
predictions = load_predictions(h5_file_path)

water_coverage = calculate_water_percentage(predictions, water_class_label=0)


num_tiles, num_months = water_coverage.shape
water_coverage_df = pd.DataFrame(water_coverage, columns=[f'Month {i+1}' for i in range(num_months)])
water_coverage_df['Tile'] = [f'Tile {i+1}' for i in range(num_tiles)]
water_coverage_df.set_index('Tile', inplace=True)

mean_water_coverage = water_coverage_df.mean(axis=0)


# plot part
plt.figure(figsize=(12, 6))
for tile in range(num_tiles):
    plt.plot(range(1, num_months + 1), water_coverage[tile, :], alpha=0.5, label=f'Tile {tile+1}')

plt.plot(range(1, num_months + 1), mean_water_coverage, color='black', linewidth=2, label='Mean Trend')
plt.title('Water Coverage Trends Over the Year (Excluding Isolated Pixels)')
plt.xlabel('Month')
plt.ylabel('Water Coverage (%)')
plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1.05), fontsize='small')
plt.grid()
plt.tight_layout()
plt.show()

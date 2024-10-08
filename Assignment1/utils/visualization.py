import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def draw_rectangular(img, bbox, color='r', linewidth=2):
    top_left = bbox[0]
    bottom_right = bbox[1]
    row_start, col_start = top_left
    row_end, col_end = bottom_right

    assert 0 <= row_start < row_end <= img.shape[0], "Invalid row coordinate."
    assert 0 <= col_start < col_end <= img.shape[1], "Invalid column coordinate."

    width = col_end - col_start
    height = row_end - row_start

    fig, ax = plt.subplots(figsize=(10, 10))
    rect = patches.Rectangle((col_start, row_start), width, height, linewidth=linewidth, edgecolor=color,
                             facecolor='none')
    ax.imshow(img)
    ax.add_patch(rect)
    plt.show()


def show_histogram(arr, ):
    assert arr.shape == ()
    hist, bin_edges = np.histogram(all_data_combined, bins='auto')
    zero_bin_index = np.digitize(0, bin_edges) - 1

    hist_without_zero = np.delete(hist, zero_bin_index)
    bin_edges_without_zero = np.delete(bin_edges, zero_bin_index)

    plt.figure(figsize=(10, 4))
    plt.bar(bin_edges_without_zero[:-1], hist_without_zero, width=np.diff(bin_edges_without_zero), edgecolor=edgecolor,
            align='edge')
    plt.xlabel('Pixel Value')
    plt.ylabel('Frequency')
    plt.title(f'Histogram of Pixel Values (Zeros Excluded) of 3 train tiles on {band_RGBN[band_num]} Band')
    plt.show()







if __name__ == '__main__':
    rgb_img = np.random.rand(100, 100, 3)
    bbox = [[5, 10], [60, 20]]
    draw_rectangular(img=rgb_img, bbox=bbox)

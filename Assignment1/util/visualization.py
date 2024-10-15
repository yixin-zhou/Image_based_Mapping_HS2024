import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap


def draw_rectangular(img, bbox, color='r', linewidth=2):
    top_left = bbox[0]
    bottom_right = bbox[1]
    row_start, col_start = top_left
    row_end, col_end = bottom_right

    assert 0 <= row_start < row_end <= img.shape[0], "Invalid row coordinate."
    assert 0 <= col_start < col_end <= img.shape[1], "Invalid column coordinate."

    width = col_end - col_start
    height = row_end - row_start

    fig, ax = plt.subplots(figsize=(7, 7))
    rect = patches.Rectangle((col_start, row_start), width, height, linewidth=linewidth, edgecolor=color,
                             facecolor='none')
    ax.imshow(img)
    ax.add_patch(rect)
    plt.show()


def plot_true_color_and_cloud_mask(normalize_img, cloud_mask, title, savepath=None, show=False, labels=None):
    if labels is None:
        labels = {0: 'background', 1: 'clouds', 2: 'cloud artefacts', 99: 'no label'}

    colors = ['black', 'white', 'blue', 'red']
    cmap = mcolors.ListedColormap(colors)
    bounds = [-0.5, 0.5, 1.5, 2.5, 99.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    cloud_mask = np.where(cloud_mask == 99, 3, cloud_mask)

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))

    rgb_img = normalize_img[:, :, :3]
    axs[0].imshow(rgb_img)
    axs[0].axis('on')

    im = axs[1].imshow(cloud_mask, cmap=cmap, norm=norm)
    axs[1].axis('on')

    patches = [mpatches.Patch(color=colors[i], label=labels[k]) for i, k in enumerate([0, 1, 2, 99])]
    axs[1].legend(handles=patches, loc='upper right', fontsize=12)

    fig.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(savepath, dpi=300)
    if show:
        plt.show()


def plot_valid_area(bool_array, title='', savepath=None, show=False):
    int_array = bool_array.astype(int)
    plt.imshow(int_array, cmap='gray', interpolation='nearest')
    plt.title(title)
    true_patch = mpatches.Patch(color='white', label='True')
    false_patch = mpatches.Patch(color='black', label='False')
    plt.legend(handles=[true_patch, false_patch], loc='upper left')
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=300)
        # tqdm.write(f'The plot of bool array has been exported to {savepath}.')
    if show:
        plt.show()


def plot_pixel_type_histogram(pixel_type_arr, title):
    fig, ax = plt.subplots(figsize=(7, 4))
    categories = np.array([1, 2, 3, 4])
    unique, counts = np.unique(pixel_type_arr, return_counts=True)

    count_dict = dict(zip(unique, counts))

    counts_full = [count_dict.get(cat, 0) for cat in categories]

    plt.bar(categories, counts_full, width=0.4)
    plt.xlabel('Pixel Type')
    plt.ylabel('Frequency')
    plt.title(title)

    category_labels = ['all background', 'all clouds', 'background or clouds', 'not considered']
    plt.xticks(categories, category_labels)

    plt.show()


def plot_pixel_type(pixel_type, title='Pixel Type Visualization'):
    colors = ['blue', 'green', 'red']
    cmap = ListedColormap(colors)

    pixel_type_mapped = np.zeros_like(pixel_type)
    pixel_type_mapped[pixel_type == 1] = 0
    pixel_type_mapped[pixel_type == 3] = 1
    pixel_type_mapped[pixel_type == 4] = 2

    plt.figure(figsize=(8, 8))
    im = plt.imshow(pixel_type_mapped, cmap=cmap)

    patches = [mpatches.Patch(color=colors[0], label='All background (1)'),
               mpatches.Patch(color=colors[1], label='background and clouds (3)'),
               mpatches.Patch(color=colors[2], label='Not considered (4)')]
    plt.legend(handles=patches, loc='upper right', fontsize=10)

    plt.title(title)
    plt.axis('off')
    plt.show()


def visualize_training_set(normalize_img, training_set, title=''):
    rgb_img = normalize_img[:, :, :3]
    plt.figure(figsize=(10, 10))
    plt.imshow(rgb_img)

    training_indices = np.argwhere(training_set == True)
    row_indices = training_indices[:, 0]
    col_indices = training_indices[:, 1]
    plt.scatter(col_indices, row_indices, s=20, c='red', marker='o', label='Training Set')
    plt.legend(fontsize=16)
    plt.title(title)
    plt.show()



def plot_class_comparison(array1, array2, title, labels=None, savepath=None, show=False):
    if labels is None:
        labels = {0: 'background', 1: 'clouds', 2: 'cloud artefacts', 99: 'no label'}

    colors = ['black', 'white', 'blue', 'red']
    cmap = mcolors.ListedColormap(colors)
    bounds = [-0.5, 0.5, 1.5, 2.5, 99.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    array1 = np.where(array1 == 99, 3, array1)
    array2 = np.where(array2 == 99, 3, array2)

    fig, axs = plt.subplots(1, 2, figsize=(16, 8))

    im1 = axs[0].imshow(array1, cmap=cmap, norm=norm)
    axs[0].axis('on')
    axs[0].set_title("ground truth")

    im2 = axs[1].imshow(array2, cmap=cmap, norm=norm)
    axs[1].axis('on')
    axs[1].set_title("predict")

    patches = [mpatches.Patch(color=colors[i], label=labels[k]) for i, k in enumerate([0, 1, 2, 99])]
    axs[1].legend(handles=patches, loc='upper right', fontsize=12)

    fig.suptitle(title, fontsize=16)

    plt.tight_layout()

    if savepath:
        plt.savefig(savepath, dpi=300)

    if show:
        plt.show()


















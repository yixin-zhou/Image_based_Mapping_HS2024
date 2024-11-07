import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from util.eval import check_array_type
import os
import matplotlib.patches as patches
import re


def draw_rectangular(img, bbox, title='', color='r', linewidth=2):
    top_left = bbox[0]
    bottom_right = bbox[1]
    row_start, col_start = top_left
    row_end, col_end = bottom_right

    assert 0 <= row_start < row_end <= img.shape[0], "Invalid row coordinate."
    assert 0 <= col_start < col_end <= img.shape[1], "Invalid column coordinate."

    width = col_end - col_start
    height = row_end - row_start

    fig, ax = plt.subplots(figsize=(6, 6))
    rect = patches.Rectangle((col_start, row_start), width, height, linewidth=linewidth, edgecolor=color,
                             facecolor='none')
    ax.imshow(img[:, :, :3])
    ax.add_patch(rect)
    plt.title(title)
    plt.tight_layout()
    plt.show()


def histogram2d(y_true, y_pred, title='', savepath=None, show=True, fontsize=13):
    y_true = y_true.cpu().numpy() if check_array_type(y_true) == 'tensor' else y_true
    y_pred = y_pred.cpu().numpy() if check_array_type(y_pred) == 'tensor' else y_pred

    assert y_true.shape == y_pred.shape, f"The shape of y_pred({y_pred.shape}) and y_true({y_true.shape}) is different."
    # assert np.min(y_pred) > 0, "The minimum value of y_pred is lower than 0."

    y_true = y_true.flatten()
    y_pred = y_pred.flatten()

    plt.figure(figsize=(6, 5))
    ax = sns.histplot(x=y_true, y=y_pred, bins=100, pmax=0.9, cmap='Reds', cbar=True)

    cbar = ax.collections[0].colorbar
    cbar.set_label('Number of pixels', fontsize=fontsize)

    max_value = max(np.max(y_true), np.max(y_pred))
    plt.plot([0, max_value], [0, max_value], 'k--', linewidth=1)

    plt.xlim(0, max_value)
    plt.ylim(0, max_value)
    plt.xlabel('Ground truth [m]', fontsize=fontsize)
    plt.ylabel('Prediction [m]', fontsize=fontsize)
    plt.title(title)
    plt.tight_layout()

    if savepath is not None:
        dir = os.path.dirname(savepath)
        os.makedirs(dir, exist_ok=True)
        plt.savefig(savepath, dpi=300)
        print(f"The 2D histplot has been saved to {savepath}")
    if show:
        plt.show()


def visualize_1darray(y1, y2=None, y1_title='', y2_title=None, title='', cbar_label='', savepath=None, show=True,
                      fontsize=13, error_map=False):
    y1 = y1.cpu().numpy() if check_array_type(y1) == 'tensor' else y1
    y1 = np.squeeze(y1)

    if y2 is not None:
        y2 = y2.cpu().numpy() if check_array_type(y2) == 'tensor' else y2
        y2 = np.squeeze(y2)

    if y2 is None:
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
        im = ax.imshow(y1, cmap='plasma')
        cbar = plt.colorbar(im, ax=ax, shrink=1)
        cbar.set_label(cbar_label, fontsize=fontsize)
    else:
        if not error_map:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

            # print("y1 min:", np.min(y1), "y1 max:", np.max(y1))
            # print("y2 min:", np.min(y2), "y2 max:", np.max(y2))

            im1 = ax1.imshow(y1, cmap='plasma', vmin=np.nanmin([y1, y2]), vmax=np.nanmax([y1, y2]))
            im2 = ax2.imshow(y2, cmap='plasma', vmin=np.nanmin([y1, y2]), vmax=np.nanmax([y1, y2]))

            cbar = fig.colorbar(im2, ax=[ax1, ax2], orientation='vertical', shrink=1)
            cbar.set_label(cbar_label, fontsize=fontsize)

            ax1.set_xlabel(y1_title, fontsize=fontsize)
            ax2.set_xlabel(y2_title, fontsize=fontsize)
        else:
            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 5), constrained_layout=True)
            error = y1 - y2
            im1 = ax1.imshow(y1, cmap='plasma', vmin=np.nanmin([y1, y2]), vmax=np.nanmax([y1, y2]))
            im2 = ax2.imshow(y2, cmap='plasma', vmin=np.nanmin([y1, y2]), vmax=np.nanmax([y1, y2]))
            im3 = ax3.imshow(error, cmap='seismic', vmin=-np.nanmax(np.abs(error)), vmax=np.nanmax(np.abs(error)))

            cbar1 = fig.colorbar(im1, ax=ax1, orientation='vertical', shrink=1)
            cbar1.set_label(cbar_label, fontsize=fontsize)

            cbar2 = fig.colorbar(im2, ax=ax2, orientation='vertical', shrink=1)
            cbar2.set_label(cbar_label, fontsize=fontsize)

            cbar3 = fig.colorbar(im3, ax=ax3, orientation='vertical', shrink=1)
            cbar3.set_label('Height Difference [m]', fontsize=fontsize)

            ax1.set_xlabel(y1_title, fontsize=fontsize)
            ax2.set_xlabel(y2_title, fontsize=fontsize)
            ax3.set_xlabel('Error', fontsize=fontsize)


    fig.suptitle(title, fontsize=fontsize)

    if savepath is not None:
        dir = os.path.dirname(savepath)
        os.makedirs(dir, exist_ok=True)
        plt.savefig(savepath, dpi=300)
        print(f"The visualized arrays have been saved to {savepath}")

    if show:
        plt.show()


def visualize_true_color(true_color, title='', savepath=None, show=True, fontsize=13):
    plt.figure(figsize=(6, 5))
    plt.imshow(true_color[:, :, :3])
    plt.axis('on')
    plt.title(title)
    plt.tight_layout()

    if savepath is not None:
        dir = os.path.dirname(savepath)
        os.makedirs(dir, exist_ok=True)
        plt.savefig(savepath, dpi=300)
        print(f"The 2D histplot has been saved to {savepath}")
    if show:
        plt.show()


def visualize_loss_curve(train_losses, val_losses, title='', savepath=None, show=True):
    plt.figure(figsize=(6, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if savepath is not None:
        dir = os.path.dirname(savepath)
        os.makedirs(dir, exist_ok=True)
        plt.savefig(savepath, dpi=300)
        print(f'The train/val loss curve has been saved to {savepath}')
    if show:
        plt.show()


def plot_histogram(data, bins=30, color='skyblue'):
    """
    Plots the distribution histogram of a given NumPy array.

    Parameters:
    - data (numpy.ndarray): The input array to plot.
    - bins (int): Number of bins in the histogram (default is 30).
    - color (str): Color of the histogram bars (default is 'skyblue').
    """
    data = data.ravel()
    data = data[data != 0]
    plt.figure(figsize=(6, 5))
    plt.hist(data, bins=bins, color=color, edgecolor='black')
    plt.xlabel('Value')
    plt.ylabel('Frequency')
    plt.grid(axis='y', alpha=0.75)
    plt.show()


if __name__ == '__main__':
    data = np.random.rand(100, 100) * 60
    visualize_1darray(data)

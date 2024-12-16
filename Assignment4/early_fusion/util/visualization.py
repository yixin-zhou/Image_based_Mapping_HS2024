import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import numpy as np
from util.dw_type import DynamicWorldLabels
from util.tools import check_array_type, load_params
import os
from enum import Enum
import h5py
from PIL import Image


def visualize_true_color(img, title='', title_loc='bottom', savepath=None, show=True, verbose=False):
    assert img.shape[-1] == 3 or img.shape[-1] == 4, "The input channel of true color array should either be 3 or 4."
    assert title_loc=='bottom' or title_loc=='top', "The location of title should either be 'bottom' or 'top'."
    img = img.cpu().numpy() if check_array_type(img) == 'tensor' else img

    img = img[:, :, :3] if img.shape[-1] == 4 else img
    fig, ax = plt.subplots(figsize=(6, 5))
    plt.imshow(img)
    plt.axis('on')
    if title_loc == 'top':
        plt.title(title)
    elif title_loc == 'bottom':
        plt.xlabel(title)
    plt.tight_layout()
    if savepath is not None:
        dir = os.path.dirname(savepath)
        os.makedirs(dir, exist_ok=True)
        plt.savefig(savepath, dpi=300)
        if verbose:
            print(f"The true color image {title} has been saved to {savepath}")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def visualize_dw_type(data, labels_enum=DynamicWorldLabels, legend=True,
                      title='', title_loc='bottom', savepath=None,
                      show=True, verbose=False):
    data = data.cpu().numpy() if check_array_type(data) == 'tensor' else data

    labels = {label.value: label.name.replace("_", " ").title() for label in labels_enum}
    print('Total labels: ', len(labels))
    colors = [
        "#0000FF",  # Water (Blue)
        "#008000",  # Trees (Green)
        "#7CFC00",  # Grass (Light Green)
        "#2E8B57",  # Flooded Vegetation (Dark Green)
        "#FFD700",  # Crops (Yellow)
        "#8B4513",  # Shrubs (Brown)
        "#696969",  # Built-up (Dark Grey)
        "#D2B48C",  # Bare (Tan)
        "#FFFFFF",  # Snow and Ice (White)
        "#87CEEB",  # No Data (Light Blue)
        "#FF4500",  # Cloud (Orange Red)
    ]

    if len(colors) < len(labels):
        raise ValueError("Not enough colors defined for the labels in the Enum.")

    cmap = ListedColormap(colors[:len(labels)])
    norm = plt.Normalize(vmin=0, vmax=len(labels) - 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(data, aspect="equal", cmap=cmap, norm=norm)
    ax.set_xticks([])
    ax.set_yticks([])

    handles = [
        plt.Line2D([0], [0], marker="s", color=colors[i], linestyle="None", markersize=10, label=labels[i])
        for i in range(len(labels))
    ]

    if legend:
        legend = ax.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(1.02, 0.35),
            borderaxespad=0.,
            title="Dynamic World Labels",
            title_fontsize=13,
            fontsize=12,
            frameon=False
        )

        # legend.get_frame().set_edgecolor("black")
        # legend.get_frame().set_linewidth(1.5)
        # legend.get_frame().set_boxstyle("Square")

    if title_loc=='bottom':
        ax.set_xlabel(title)
    elif title_loc == 'top':
        ax.set_title(title)

    plt.subplots_adjust(left=0.02, right=0.8, top=0.95, bottom=0.05)
    plt.axis('on')
    plt.tight_layout(rect=[0, 0, 0.85, 1])

    if savepath is not None:
        dir = os.path.dirname(savepath)
        os.makedirs(dir, exist_ok=True)
        plt.savefig(savepath, dpi=300)
        if verbose:
            print(f"The visualized DynamicWorld type {title} has been saved to {savepath}")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def visualize_1darray(y1, y2=None, y1_title='', y2_title=None, title='', cbar_label='', savepath=None, show=True,
                      fontsize=13, error_map=False, verbose=False):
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
        if verbose:
            print(f"The visualized arrays have been saved to {savepath}")

    if show:
        plt.show()
    plt.close(fig)
    return fig


def visualize_cloud_mask(cloud_mask, title='', labels=None, title_loc='bottom', savepath=None,
                         show=True, verbose=False):
    if labels is None:
        labels = {0: 'Background', 1: 'Clouds'}

    colors = ['black', 'white']  # 0: black, 1: white
    cmap = mcolors.ListedColormap(colors)
    bounds = [-0.5, 0.5, 1.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cloud_mask, cmap=cmap, norm=norm)
    ax.axis('on')

    if title_loc == 'bottom':
        ax.set_xlabel(title)
    elif title_loc == 'top':
        ax.set_title(title)
    plt.tight_layout()
    if savepath is not None:
        dir = os.path.dirname(savepath)
        os.makedirs(dir, exist_ok=True)
        plt.savefig(savepath, dpi=300)
        if verbose:
            print(f"The cloud mask visualization has been saved to {savepath}")
    if show:
        plt.show()
    plt.close(fig)
    return fig


def visualize_all(image_paths, save_path):
    images = [Image.open(img_path) for img_path in image_paths]

    min_height = min(img.height for img in images)
    images = [img.resize((int(img.width * min_height / img.height), min_height), Image.Resampling.LANCZOS) for img in
              images]

    total_width = sum(img.width for img in images)

    result = Image.new("RGB", (total_width, min_height))

    current_x = 0
    for img in images:
        result.paste(img, (current_x, 0))
        current_x += img.width

    result.save(save_path)
    print(f"Image saved to {save_path}")


def visualize_bool_mask(bool_mask, title="", savepath=None, show=True):
    if not isinstance(bool_mask, np.ndarray):
        raise ValueError("Input must be a numpy array.")
    if bool_mask.dtype != np.bool_:
        raise ValueError("Input array must be of boolean type.")

    cmap = mcolors.ListedColormap(['black', 'white'])
    bounds = [-0.5, 0.5, 1.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(bool_mask, cmap=cmap, norm=norm)

    legend_patches = [
        mpatches.Patch(color='white', label='Valid Area (True)'),
        mpatches.Patch(color='black', label='Invalid Area (False)')
    ]
    ax.legend(handles=legend_patches, loc='upper right', fontsize=10, frameon=True, title="Legend")

    ax.set_xlabel(title, fontsize=14)
    plt.tight_layout()
    if savepath is not None:
        dir_name = os.path.dirname(savepath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to {savepath}")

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


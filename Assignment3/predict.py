import os
import h5py
import torch
import numpy as np

from util.dw_type import DynamicWorldLabels
from util.tools import seed, load_params
from util.visualization import visualize_1darray, visualize_loss_curve, visualize_dw_type
from dataset import SentinelDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import SegNetMultiTask, DeepSegNetMultiTask, UNetBasic

# Load configuration
config = load_params()

# Extract model training parameters
month_list = config['month_list']
model_name = config['model_name']
project_name = config['project_name']
wandb_key = config['wandb_key']
seeds = config['SEED']
patch_size = config['patch_size']  # Patch size for training
batch_size = config['batch_size']  # Batch size for training
stride = config['stride']  # Stride for patch extraction
device = config['device']
num_workers = config['num_workers']  # Number of workers for DataLoader
aggregation = config['aggregation']
month_list = config['month_list']


save_path = os.path.join('results', model_name, project_name)
os.makedirs(save_path, exist_ok=True)

# Load the model and move it to GPU
pth_path = os.path.join(save_path, f'{model_name}_{project_name}'+'_best.pth')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes_main = len(DynamicWorldLabels)
model = UNetBasic(in_channels=6, num_classes_main=num_classes_main, num_classes_aux=2)
model.load_state_dict(torch.load(pth_path))
model = model.to(device)
model.eval()

with h5py.File(os.path.join(save_path, f"{project_name}_predicted_DW.h5"), 'w') as f1, h5py.File(os.path.join(save_path, f"{project_name}_predicted_CLOUD.h5"), 'w') as f2:
    for month in month_list:
        plot_savepath = os.path.join(save_path, "plots")
        test_dataset = SentinelDataset(filepath=f'data/test_merged.h5',
                             patch_size=patch_size,
                             stride=stride,
                             month=month,
                             invalid_indices=[],
                             row_col=True)

        testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        # Create two blank torch tensor to store
        original_height, original_width = test_dataset.height, test_dataset.width
        output_dw = torch.zeros((original_height, original_width), dtype=torch.uint8, device=device)
        output_cloud = torch.zeros((original_height, original_width), dtype=torch.uint8, device=device)
        counts = torch.zeros((original_height, original_width), dtype=torch.float, device=device)

        with torch.no_grad():
            for patches, _, _, rows, cols in tqdm(testloader, desc=f'Predicting for test data on {month}'):
                patches = patches.to(dtype=torch.float32, device=device)
                outputs = model(patches)
                main_preds = outputs['main']
                aux_preds = outputs['aux']

                for i in range(patches.size(0)):
                    row = rows[i].item()
                    col = cols[i].item()

                    main_patch_pred = torch.argmax(main_preds[i], dim=0)
                    aux_patch_pred = torch.argmax(aux_preds[i], dim=0)

                    output_dw[row:row + test_dataset.patch_size, col:col + test_dataset.patch_size] += main_patch_pred
                    output_cloud[row:row + test_dataset.patch_size, col:col + test_dataset.patch_size] += aux_patch_pred
                    counts[row:row + test_dataset.patch_size, col:col + test_dataset.patch_size] += 1

        if aggregation == 'majority':
                output_dw = (output_dw.float() / counts).round().byte()
                output_cloud = (output_cloud.float() / counts).round().byte()
        elif aggregation == 'average':
            output_dw = (output_dw.float() / counts).byte()
            output_cloud = (output_cloud.float() / counts).byte()
        else:
            raise ValueError("Unsupported aggregation method. Use 'majority' or 'average'.")

        f1.create_dataset(month,
                         data=output_dw.cpu(),
                         compression="gzip",
                         compression_opts=9)

        f2.create_dataset(month,
                          data=output_cloud.cpu(),
                          compression="gzip",
                          compression_opts=9)

        visualize_dw_type(output_dw,
                          title=f'Predicted DynamicWorld Labels on {month}',
                          title_loc='bottom',
                          savepath=os.path.join(plot_savepath, f"predicted_DW_{month}.png"),
                          show=False)

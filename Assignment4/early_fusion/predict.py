import os
import h5py
import torch
import numpy as np

from util.dw_type import DynamicWorldLabels
from util.tools import seed, load_params
from util.visualization import visualize_1darray, visualize_loss_curve, visualize_dw_type
from dataset import EarlyFusionSentinelDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import CNNEarlyFusionNetMultiScale
from torchmetrics.classification import MulticlassPrecision, MulticlassRecall, MulticlassF1Score

# Load configuration
config = load_params()
num_classes_main = len(DynamicWorldLabels)

# Extract model parameters
month_list = config['month_list']
model_name = config['model_name']
project_name = config['project_name']
seeds = config['SEED']
project_timestamp = config['timestamp']
patch_size = config['patch_size']  # Patch size for training
batch_size = config['batch_size']  # Batch size for training
num_epochs = config['epoch']  # Number of epochs
num_workers = config['num_workers']  # Number of workers for DataLoader
learning_rate = config['learning_rate']  # Learning rate for optimizer
l2_lambda = config['l2_lamda']  # L2 regularization (weight decay)

save_space = os.path.join('results', project_name)
pth_path = os.path.join(save_space, f'{project_name}'+'_best_29.pth')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Load the model and move it to GPU
model = CNNEarlyFusionNetMultiScale(num_classes=num_classes_main, input_channels=project_timestamp * 6)
model.load_state_dict(torch.load(pth_path), strict=True)
model = model.to(device)
model.eval()

test_handles = h5py.File(f'data/reorganized_test/test_chunks_{project_timestamp}.h5')
test_dataset = EarlyFusionSentinelDataset(hdf5_handle=test_handles,
                                          invalid_indices = [],
                                          project_timestamp=project_timestamp,
                                          mode='test')
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

with h5py.File(os.path.join(save_space, f"{project_name}_chunks_predicted_DW.h5"), 'w') as f:
    patch_size = 128
    max_patches_num = None
    dataset = f.create_dataset('patches',
                                shape=(0, patch_size, patch_size),
                                maxshape=(max_patches_num, patch_size, patch_size),
                                chunks=(1, patch_size, patch_size)
                                )
    patch_count = 0

    with torch.no_grad():
         for batches, dw_labels in tqdm(test_dataloader, desc='Predicting for test data'):
            patches = batches.to(device)
            predictions = model(patches) # [batch_size, H, W, num_classes]

            predictions_array = torch.argmax(predictions, dim=3).cpu().numpy()
            patch_num = predictions_array.shape[0]
            dataset.resize(patch_count + patch_num, axis=0)
            dataset[patch_count:patch_count + patch_num, :, :] = predictions_array
            patch_count += patch_num

    print(f"Total number of patches: {patch_count}")
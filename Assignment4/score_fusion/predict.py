import os
import h5py
import torch
import numpy as np
import torch.nn as nn
from util.dw_type import DynamicWorldLabels
from util.tools import load_params, seed, embed_input_patch
from util.visualization import visualize_1darray, visualize_loss_curve, visualize_dw_type
from dataset import SentinelDataset
from torch.utils.data import DataLoader
from tqdm import tqdm
from model import CNN3DLateFusionNet

# Load configuration
config = load_params()
# Extract model training parameters
month_list = config['month_list']
model_name = config['model_name']
project_name = config['project_name']
wandb_key = config['wandb_key']
seeds = config['SEED']
project_timestamp = config['timestamp']
embed_dim = config['embed_dim']
patch_size = config['patch_size']  # Patch size for training
batch_size = config['batch_size']  # Batch size for training
stride = config['stride']  # Stride for patch extraction
num_epochs = config['epoch']  # Number of epochs
num_workers = config['num_workers']  # Number of workers for DataLoader
learning_rate = config['learning_rate']  # Learning rate for optimizer
l2_lambda = config['l2_lamda']  # L2 regularization (weight decay)
aggregation = config['aggregation']
device = config['device']

seed(seeds)
save_path = os.path.join('results', project_name)
os.makedirs(save_path, exist_ok=True)

# Load the model and move it to GPU
pth_path = os.path.join(save_path, f'{project_name}' + '_best.pth')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_classes_main = len(DynamicWorldLabels)

model = CNN3DLateFusionNet(num_classes=num_classes_main,
                           embed_dim=embed_dim,
                           time_steps=project_timestamp)

model.load_state_dict(torch.load(pth_path))
model = model.to(device)
model.eval()

n = 5
keys_combination_5 = [['Sep', 'Oct', 'Nov', 'Dec', 'Jan'],
                      ['Oct', 'Nov', 'Dec', 'Jan', 'Feb'],
                      ['Nov', 'Dec', 'Jan', 'Feb', 'Mar'],
                      ['Dec', 'Jan', 'Feb', 'Mar', 'Apr']]
for i in range(len(month_list) - n + 1):
    keys_combination_5.append([month_list[i], month_list[i + 1],
                               month_list[i + 2], month_list[i + 3], month_list[i + 4]])

embedding = nn.Embedding(num_classes_main, embed_dim).to(device)

with h5py.File(os.path.join(save_path, f"{project_name}_predicted_DW_Hard_{project_timestamp}.h5"), 'w') as f1:
    for key_combination in keys_combination_5:
        plot_savepath = os.path.join(save_path, "plots")
        test_dataset = SentinelDataset(filepath=f'data/DeepSegNet_predicted_DW.h5',
                                       patch_size=patch_size,
                                       stride=stride,
                                       key_combination=key_combination,
                                       invalid_indices=[],
                                       project_timestamp=project_timestamp,
                                       row_col=True)

        testloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        # Create two blank torch tensor to store
        original_height, original_width = test_dataset.height, test_dataset.width
        output_dw = torch.zeros((original_height, original_width), dtype=torch.uint8, device=device)
        counts = torch.zeros((original_height, original_width), dtype=torch.float, device=device)

        with torch.no_grad():
            for patches, rows, cols in tqdm(testloader, desc=f'Predicting for test data on {key_combination[-1]}'):
                patches = patches.long().to(device=device)
                embedded_input = embed_input_patch(patches, embedding=embedding, embed_dim=embed_dim)
                main_preds = model(embedded_input)

                for i in range(patches.size(0)):
                    row = rows[i].item()
                    col = cols[i].item()

                    main_patch_pred = torch.argmax(main_preds[i], dim=-1)

                    output_dw[row:row + test_dataset.patch_size, col:col + test_dataset.patch_size] += main_patch_pred

                    counts[row:row + test_dataset.patch_size, col:col + test_dataset.patch_size] += 1

        if aggregation == 'majority':
            output_dw = (output_dw.float() / counts).round().byte()
        elif aggregation == 'average':
            output_dw = (output_dw.float() / counts).byte()
        else:
            raise ValueError("Unsupported aggregation method. Use 'majority' or 'average'.")

        month = key_combination[-1]
        f1.create_dataset(month,
                          data=output_dw.cpu(),
                          compression="gzip",
                          compression_opts=9)

        visualize_dw_type(output_dw,
                          title=f'Predicted DynamicWorld Labels on {month}',
                          title_loc='bottom',
                          savepath=os.path.join(plot_savepath, f"predicted_DW_{month}.png"),
                          show=False)

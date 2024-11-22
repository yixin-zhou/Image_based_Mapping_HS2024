import torch.nn as nn
import torch.optim as optim
from util.tools import load_params, seed, load_invalid_indices
from util.dw_type import DynamicWorldLabels
from model import SegNetMultiTask, DeepLabV3MultiTask
import torch
from tqdm import tqdm
import os
from torch.utils.data import DataLoader, ConcatDataset
from dataset import SentinelDataset, SentinelTestDataset
from util.visualization import visualize_loss_curve
from util.eval import model_eval
import json
import h5py

# Load configuration
config = load_params()
# Extract model training parameters
month_list = config['month_list']
model_name = config['model_name']
project_name = config['project_name']
seeds = config['SEED']
patch_size = config['patch_size']  # Patch size for training
batch_size = config['batch_size']  # Batch size for training
stride = config['stride']  # Stride for patch extraction
num_workers = config['num_workers']  # Number of workers for DataLoader
device = config['device']

num_classes_main = len(DynamicWorldLabels)

seed(seeds)
    
save_space = os.path.join('results', model_name, project_name)
os.makedirs(save_space, exist_ok=True)  # Create the save directory

# Load trained model
pth_path = os.path.join(save_space, f'{model_name}_{project_name}'+'_best.pth')  ### Change the path to the model file
if not os.path.exists(pth_path):
    raise FileNotFoundError(f'The model file {pth_path} does not exist. Please train the model first.')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SegNetMultiTask(num_classes_main=num_classes_main,
                        num_classes_aux=2).to(device)  ### Change the model to the model you used
model.load_state_dict(torch.load(pth_path), strict=True)
model.eval()


for month in month_list:
    # Build test dataset and dataloader
    testset = SentinelTestDataset(filepath='data/test_merged.h5', ###
                              patch_size=patch_size,
                              stride=stride,
                              month=month,
                              row_col=True)

    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    # Initialize output result
    original_height, original_width = testset.height, testset.width
    output_DW = torch.zeros((original_height, original_width), dtype=torch.float, device=device)
    counts = torch.zeros((original_height, original_width), dtype=torch.float, device=device)

    test_predict_path = os.path.join(save_space, f'{model_name}_{project_name}_test_predict.h5')

    # Predict for test data
    with torch.no_grad():
        for patches, cloud_patches, dw_patches, rows, cols in tqdm(testloader, desc='Predicting for test data'):
            
            # fill the nan values in the patches
            patches[torch.isnan(patches)] = 0.0
            patches = patches.to(dtype=torch.float32, device=device)
            print(f"patches shape: {patches.shape}")
            outputs = model(patches)
            outputs = outputs['main'].squeeze()

            print(f"outputs shape: {outputs.shape}")

            for output, row, col in zip(outputs, rows, cols):
                print(f"output shape: {output.shape}")
                print(f"output_DW shape: {output_DW.shape}")

                output_DW[row:row + patch_size, col:col + patch_size] += output
                counts[row:row + patch_size, col:col + patch_size] += 1

    output_DW /= torch.maximum(counts, torch.ones_like(counts))
    output_DW = output_DW.round().int()
    output_DW[output_DW < 0] = 0

    # Save the output result
    with h5py.File(test_predict_path, 'a') as f:
        f.create_dataset(month, data=output_DW.cpu().numpy(), compression="gzip", compression_opts=5)

# Evaluate the model
ground_truth_path = 'data/test_merged.h5' ###
results_path = os.path.join(save_space, f'{model_name}_{project_name}_results.json')
results = model_eval(y_true_path=ground_truth_path,
                          y_pred_path=test_predict_path,
                          save_path=results_path)

# Print the evaluation results
# TODO: per class?
metrics = ['precision', 'recall', 'f1-score', 'kappa']
print(f"Evaluation results for {model_name}_{project_name}:")
print(f"Average precision:{sum(results['precision'].values())/12}")
print(f"Average recall:{sum(results['recall'].values())/12}")
print(f"Average f1-score:{sum(results['f1-score'].values())/12}")
print(f"Average kappa:{sum(results['kappa'].values())/12}")

# visualize_1darray(y1=ground_truth,
#                   y2 = output_CH,
#                   y1_title='Ground Truth',
#                   y2_title='Prediction',
#                   cbar_label='Height [m]',
#                   savepath=os.path.join(SAVE_SPACE, f"{MODEL_NAME}_{PROJECT_NAME}_results_compare.png"),
#                   error_map=True,
#                   show=False)
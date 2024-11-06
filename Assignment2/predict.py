import os
import h5py
import torch
import numpy as np
from util.tool import seed, calculate_SAR_stat
from util.eval import model_evaluation
from util.visualization import histogram2d, visualize_1darray, visualize_loss_curve
from dataset import SentinelDataset, NormalizeTransform
from torch.utils.data import DataLoader
from tqdm import tqdm

MODEL_NAME = "Unet"
PROJECT_NAME = f"baseline_without_SAR"
SAVE_SPACE = f'result/{MODEL_NAME}/{PROJECT_NAME}'
WANDB_KEY = '78ca1f862ad9d2da640d58d1d18e1162a9358659'
SEED = 42
SAR = False
EXTRA_FEATURE = False
RAW_COL = True
PATCH_SIZE = 128
STRIDE = 64
BATCH_SIZE = 128
NUM_WORKERS = 10
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3
L2_LAMDA = 0.01


seed(SEED)
os.makedirs(SAVE_SPACE, exist_ok=True)

pth_path = os.path.join(SAVE_SPACE, f'{MODEL_NAME}_{PROJECT_NAME}'+'_best.pth')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.load(pth_path).to(device)
model.eval()

sar_mean = (-18.764083862304688, -12.485699653625488)
sar_std = (2.1547586917877197, 1.8342583179473877)

normalize_transform = NormalizeTransform(sar=SAR, sar_mean=sar_mean, sar_std=sar_std, extra_feature=EXTRA_FEATURE)

testset = SentinelDataset(filepath='data/test.h5',
                          patch_size=PATCH_SIZE,
                          stride=STRIDE,
                          transform=normalize_transform,
                          sar=SAR,
                          row_col=RAW_COL,
                          extra_feature=EXTRA_FEATURE)

testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

original_height, original_width = testset.height, testset.width
output_CH = torch.zeros((original_height, original_width), dtype=torch.float, device=device)
counts = torch.zeros((original_height, original_width), dtype=torch.float, device=device)

with torch.no_grad():
    for patches, _, rows, cols in tqdm(testloader, desc='Predicting for test data'):
        patches = patches.to(device)
        outputs = model(patches).squeeze().round().int()

        for output, row, col in zip(outputs, rows, cols):
            output_CH[row:row + PATCH_SIZE, col:col + PATCH_SIZE] += output
            counts[row:row + PATCH_SIZE, col:col + PATCH_SIZE] += 1

output_CH /= torch.maximum(counts, torch.ones_like(counts))

ground_truth = np.squeeze(h5py.File('data/test.h5', 'r')['CH'][:])
results = model_evaluation(y_true=ground_truth,
                           y_pred=output_CH.round())


txt_save = os.path.join(SAVE_SPACE, 'test_results.txt')
with open(txt_save, 'w') as f:
    f.write(f"MAE={results['mae']}\n")
    f.write(f"MSE={results['mse']}\n")
    f.write(f"RMSE={results['rmse']}\n")
    f.write(f"R2={results['r2']}\n")

print(f'The test results have been saved to {txt_save}')
print(f"MAE={results['mae']}, MSE={results['mse']}, RMSE={results['rmse']}, R2={results['r2']}")


# histogram2d(y_true=ground_truth,
#             y_pred=output_CH.round().int(),
#             savepath=os.path.join(SAVE_SPACE, 'test_R2_histogram.png'),
#             show=False)

visualize_1darray(y1=ground_truth,
                  y2 = output_CH,
                  y1_title='Ground Truth',
                  y2_title='Prediction',
                  cbar_label='Height [m]',
                  savepath=os.path.join(SAVE_SPACE, f"{MODEL_NAME}_{PROJECT_NAME}_results_compare.png"),
                  error_map=True,
                  show=False)
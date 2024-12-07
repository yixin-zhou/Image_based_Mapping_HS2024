import time
import h5py
from dataset import SentinelDataset
from torch.utils.data import DataLoader, ConcatDataset
from model import DeepSegNet
import torch

from preprocess import handles
from util.tools import load_params
from util.dw_type import DynamicWorldLabels
from tqdm import tqdm
import torch.nn as nn

num_classes_main = len(DynamicWorldLabels)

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
num_workers = config['num_workers']  # Number of workers for DataLoader
learning_rate = config['learning_rate']  # Learning rate for optimizer
l2_lambda = config['l2_lamda']  # L2 regularization (weight decay)
loss_weight = config['loss_weight']
device = config['device']


device = torch.device(device)

model = DeepSegNet(num_classes_main=num_classes_main).to(device)
criterion_main = nn.CrossEntropyLoss()
criterion_aux = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2_lambda)

train_dataset = ConcatDataset(
    [SentinelDataset(handle=h5py.File(f'data/train{i}_chunks.h5'))
     for i in range(1, 4)]
)

train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)

start_time = time.time()
for epoch in range(1):
    model.train()
    running_train_loss = 0.0
    for batch_idx, (input_patch, cloud_patch, dw_patch) in enumerate(
            tqdm(train_loader, desc=f"Training One Test Epoch ")):
        input_patch, cloud_patch, dw_patch = (
            input_patch.to(dtype=torch.float32, device=device),
            cloud_patch.to(device),
            dw_patch.to(device)
        )

        # assert torch.all((dw_patch >= 0) & (dw_patch < num_classes_main)), \
        #     f"dw_patch contains invalid values: {dw_patch.unique()}"
        #
        # assert torch.all((cloud_patch == 0) | (cloud_patch == 1)), \
        #     f"cloud_patch contains invalid values: {cloud_patch.unique()}"

        outputs = model(input_patch)
        main_output = outputs['main']
        aux_output = outputs['aux']

        loss_main = criterion_main(main_output, dw_patch)
        loss_aux = criterion_aux(aux_output, cloud_patch)
        loss = loss_main + loss_weight * loss_aux

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item()

    train_loss = running_train_loss / len(train_loader)

end_time = time.time()
duration = end_time - start_time
print(f'The duration of training one epoch based on Yixin\'s method is {duration}s.')
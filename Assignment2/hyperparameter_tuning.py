import torch
import torch.nn as nn
import torch.optim as optim
from dataset import SentinelDataset, NormalizeTransform
from torch.utils.data import DataLoader, ConcatDataset
from model import baselineUNet
from util.tool import seed, channel_num
from tqdm import tqdm
import wandb
import random
import os
import json

hyperparameter_space = {
    "patch_size": [64, 128],
    "l2_lambda": [0.001, 0.01, 0.1],
    "learning_rate": [0.001, 0.01],
    "loss_function": ["Huber", "MAE", "MSE"]
}

SEARCH_TRIALS = 10
TRAIN_EPOCHS = 10

best_hyperparams = None
best_val_loss = float('inf')

hyperparams_results = []

SEED = 42
seed(SEED)

for trial in range(SEARCH_TRIALS):
    patch_size = random.choice(hyperparameter_space["patch_size"])
    l2_lambda = random.choice(hyperparameter_space["l2_lambda"])
    learning_rate = random.choice(hyperparameter_space["learning_rate"])
    loss_function_name = random.choice(hyperparameter_space["loss_function"])

    if loss_function_name == "Huber":
        criterion = nn.HuberLoss()
    elif loss_function_name == "MAE":
        criterion = nn.L1Loss()
    else:
        criterion = nn.MSELoss()

    config = {
        "patch_size": patch_size,
        "l2_lambda": l2_lambda,
        "learning_rate": learning_rate,
        "loss_function": loss_function_name
    }

    wandb.init(project="Hyperparameter_Search", config=config)

    normalize_transform = NormalizeTransform(sar=False)
    train_dataset = ConcatDataset(
        [SentinelDataset(filepath=f'data/train{i}_train.h5', patch_size=patch_size, stride=96,
                         transform=normalize_transform, sar=False, extra_feature=True)
         for i in range(1, 4)]
    )
    val_dataset = ConcatDataset(
        [SentinelDataset(filepath=f'data/train{i}_validation.h5', patch_size=patch_size, stride=96,
                         transform=normalize_transform, sar=False, extra_feature=True)
         for i in range(1, 4)]
    )
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=10)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=10)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_channels = channel_num(False, True)
    model = baselineUNet(in_channels=in_channels, out_channels=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2_lambda)

    trial_val_loss = float('inf')
    for epoch in range(TRAIN_EPOCHS):
        model.train()
        for input_patch, label_patch in train_loader:
            input_patch, label_patch = input_patch.to(device), label_patch.to(device)
            optimizer.zero_grad()
            outputs = model(input_patch).squeeze()
            loss = criterion(outputs, label_patch.float())
            loss.backward()
            optimizer.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for input_patch, label_patch in val_loader:
                input_patch, label_patch = input_patch.to(device), label_patch.to(device)
                outputs = model(input_patch).squeeze()
                val_loss += criterion(outputs, label_patch.float()).item()
        val_loss /= len(val_loader)

        wandb.log({"Validation Loss": val_loss, "Epoch": epoch + 1})

        trial_val_loss = min(trial_val_loss, val_loss)

    wandb.finish()

    hyperparams_results.append({
        "patch_size": patch_size,
        "l2_lambda": l2_lambda,
        "learning_rate": learning_rate,
        "loss_function": loss_function_name,
        "val_loss": trial_val_loss
    })

    if trial_val_loss < best_val_loss:
        best_val_loss = trial_val_loss
        best_hyperparams = config

print(f"Best Hyperparameters: {best_hyperparams} with Validation Loss: {best_val_loss}")


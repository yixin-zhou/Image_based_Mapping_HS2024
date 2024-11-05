import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import SentinelDataset, NormalizeTransform
from torch.utils.data import DataLoader, ConcatDataset
from model import baselineUNet, ImprovedUNet
from util.tool import seed, calculate_SAR_stat, channel_num
from tqdm import tqdm
import wandb
from util.visualization import visualize_loss_curve

MODEL_NAME = "Unet"
PROJECT_NAME = f"improved_with_SAR"
SAVE_SPACE = f'result/{MODEL_NAME}/{PROJECT_NAME}'
WANDB_KEY = '78ca1f862ad9d2da640d58d1d18e1162a9358659'
SEED = 42
SAR = True
RAW_COL = False
EXTRA_FEATURE = True
PATCH_SIZE = 128
STRIDE = 96
BATCH_SIZE = 64
NUM_WORKERS = 10
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3
L2_LAMDA = 0.01

wandb.login(key=WANDB_KEY)

config = {
    "model": MODEL_NAME,
    'name': PROJECT_NAME,
    "learning_rate": LEARNING_RATE,
    "epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "patch_size": PATCH_SIZE,
    "stride": STRIDE,
    "sar_included": SAR,
    'L2_lamda': L2_LAMDA,
    'extra feature': EXTRA_FEATURE
}

wandb.init(project=MODEL_NAME, name=PROJECT_NAME, config=config)

seed(SEED)
os.makedirs(SAVE_SPACE, exist_ok=True)

train_losses = []
val_losses = []
# Global VV_mean=-18.764083862304688, VV_std=2.1547586917877197, VH_mean=-12.485699653625488, VH_std=1.8342583179473877
sar_mean = (-18.764083862304688, -12.485699653625488)
sar_std = (2.1547586917877197, 1.8342583179473877)

normalize_transform = NormalizeTransform(sar=SAR, sar_mean=sar_mean, sar_std=sar_std, extra_feature=EXTRA_FEATURE)

train_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_train.h5', patch_size=PATCH_SIZE, stride=STRIDE,
                     transform=normalize_transform, sar=SAR, row_col=RAW_COL,
                     extra_feature=EXTRA_FEATURE)
     for i in range(1, 4)]
)

val_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_validation.h5', patch_size=PATCH_SIZE, stride=STRIDE,
                     transform=normalize_transform, sar=SAR, row_col=RAW_COL,
                     extra_feature=EXTRA_FEATURE)
     for i in range(1, 4)]
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

in_channels = channel_num(SAR, EXTRA_FEATURE)
model = ImprovedUNet(in_channels=in_channels, out_channels=1).to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=L2_LAMDA)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

best_val_loss = float('inf')
best_model_path = os.path.join(SAVE_SPACE, f'{MODEL_NAME}_best.pth')
final_model_path = os.path.join(SAVE_SPACE, f'{MODEL_NAME}_{PROJECT_NAME}.pth')

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for batch_idx, (input_patch, label_patch) in enumerate(
            tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{NUM_EPOCHS}")):
        input_patch, label_patch = input_patch.to(device), label_patch.to(device)

        outputs = model(input_patch).squeeze()
        loss = criterion(outputs, label_patch.float())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for input_patch, label_patch in val_loader:
            input_patch, label_patch = input_patch.to(device), label_patch.to(device)

            outputs = model(input_patch).squeeze()
            loss = criterion(outputs, label_patch.float())
            val_loss += loss.item()
    val_loss /= len(val_loader)
    scheduler.step(val_loss)

    wandb.log({"Training Loss": train_loss, "Validation Loss": val_loss, "Epoch": epoch + 1})
    tqdm.write(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Training Loss: {train_loss}, Validation Loss: {val_loss}")
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model, best_model_path)
        print(f"Best model saved at epoch {epoch + 1} with Validation Loss: {val_loss}")

torch.save(model, final_model_path)
# wandb.save(final_model_path)
print("Training completed.")
wandb.finish()

visualize_loss_curve(train_losses=train_losses,
                     val_losses=val_losses,
                     title='',
                     savepath=os.path.join(SAVE_SPACE, 'loss_curve.png'))

config_savepath = os.path.join(SAVE_SPACE, 'config.json')

with open(config_savepath, "w") as json_file:
    json.dump(config, json_file, indent=4)
    print(f'The config information has been saved to {config_savepath}')

# ------------------------------------------------------------------------------------ #

MODEL_NAME = "Unet"
PROJECT_NAME = f"improved_without_SAR"
SAVE_SPACE = f'result/{MODEL_NAME}/{PROJECT_NAME}'
WANDB_KEY = '78ca1f862ad9d2da640d58d1d18e1162a9358659'
SEED = 42
SAR = False
RAW_COL = False
EXTRA_FEATURE = True
PATCH_SIZE = 128
STRIDE = 96
BATCH_SIZE = 64
NUM_WORKERS = 10
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3
L2_LAMDA = 0.01

wandb.login(key=WANDB_KEY)

config = {
    "model": MODEL_NAME,
    'name': PROJECT_NAME,
    "learning_rate": LEARNING_RATE,
    "epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "patch_size": PATCH_SIZE,
    "stride": STRIDE,
    "sar_included": SAR,
    'L2_lamda': L2_LAMDA,
    'extra feature': EXTRA_FEATURE
}

wandb.init(project=MODEL_NAME, name=PROJECT_NAME, config=config)

seed(SEED)
os.makedirs(SAVE_SPACE, exist_ok=True)

train_losses = []
val_losses = []
# Global VV_mean=-18.764083862304688, VV_std=2.1547586917877197, VH_mean=-12.485699653625488, VH_std=1.8342583179473877
sar_mean = (-18.764083862304688, -12.485699653625488)
sar_std = (2.1547586917877197, 1.8342583179473877)

normalize_transform = NormalizeTransform(sar=SAR, sar_mean=sar_mean, sar_std=sar_std, extra_feature=EXTRA_FEATURE)

train_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_train.h5', patch_size=PATCH_SIZE, stride=STRIDE,
                     transform=normalize_transform, sar=SAR, row_col=RAW_COL,
                     extra_feature=EXTRA_FEATURE)
     for i in range(1, 4)]
)

val_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_validation.h5', patch_size=PATCH_SIZE, stride=STRIDE,
                     transform=normalize_transform, sar=SAR, row_col=RAW_COL,
                     extra_feature=EXTRA_FEATURE)
     for i in range(1, 4)]
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

in_channels = channel_num(SAR, EXTRA_FEATURE)
model = ImprovedUNet(in_channels=in_channels, out_channels=1).to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=L2_LAMDA)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)

best_val_loss = float('inf')
best_model_path = os.path.join(SAVE_SPACE, f'{MODEL_NAME}_{PROJECT_NAME}_best.pth')
final_model_path = os.path.join(SAVE_SPACE, f'{MODEL_NAME}_{PROJECT_NAME}.pth')

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for batch_idx, (input_patch, label_patch) in enumerate(
            tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{NUM_EPOCHS}")):
        input_patch, label_patch = input_patch.to(device), label_patch.to(device)

        outputs = model(input_patch).squeeze()
        loss = criterion(outputs, label_patch.float())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for input_patch, label_patch in val_loader:
            input_patch, label_patch = input_patch.to(device), label_patch.to(device)

            outputs = model(input_patch).squeeze()
            loss = criterion(outputs, label_patch.float())
            val_loss += loss.item()
    val_loss /= len(val_loader)
    scheduler.step(val_loss)

    wandb.log({"Training Loss": train_loss, "Validation Loss": val_loss, "Epoch": epoch + 1})
    tqdm.write(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Training Loss: {train_loss}, Validation Loss: {val_loss}")
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model, best_model_path)
        print(f"Best model saved at epoch {epoch + 1} with Validation Loss: {val_loss}")

torch.save(model, final_model_path)
# wandb.save(final_model_path)
print("Training completed.")
wandb.finish()

visualize_loss_curve(train_losses=train_losses,
                     val_losses=val_losses,
                     title='',
                     savepath=os.path.join(SAVE_SPACE, 'loss_curve.png'))

config_savepath = os.path.join(SAVE_SPACE, 'config.json')

with open(config_savepath, "w") as json_file:
    json.dump(config, json_file, indent=4)
    print(f'The config information has been saved to {config_savepath}')

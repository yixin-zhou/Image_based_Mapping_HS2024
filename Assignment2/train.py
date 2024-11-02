import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from dataset import SentinelDataset, NormalizeTransform
from torch.utils.data import DataLoader, ConcatDataset
from model import baselineUNet
from util.tool import seed
from tqdm import tqdm
import wandb
from util.visualization import visualize_loss_curve

MODEL_NAME = "baselineUnet_NO_SAR"
SAVE_SPACE = f'result/{MODEL_NAME}'
WANDB_KEY = '78ca1f862ad9d2da640d58d1d18e1162a9358659'
SEED = 42
SAR = False
RAW_COL = False
PATCH_SIZE = 128
STRIDE = 128
BATCH_SIZE = 128
NUM_WORKERS = 10
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3
L2_LAMDA = 0.01

wandb.login(key=WANDB_KEY)

config = {
    "model": MODEL_NAME,
    "learning_rate": LEARNING_RATE,
    "epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "patch_size": PATCH_SIZE,
    "stride": STRIDE,
    "sar_included": SAR
}

wandb.init(project=MODEL_NAME, config=config)

seed(SEED)
os.makedirs(SAVE_SPACE, exist_ok=True)

train_losses = []
val_losses = []

normalize_transforms = {
    'train1': NormalizeTransform(sar=SAR,
                                 sar_mean=[-18.493898391723633, -12.055095672607422],
                                 sar_std=[1.9206088781356812, 1.7169603109359741]),
    'train2': NormalizeTransform(sar=SAR,
                                 sar_mean=[-18.511009216308594, -12.564173698425293],
                                 sar_std=[1.8536062240600586, 1.5676136016845703]),
    'train3': NormalizeTransform(sar=SAR,
                                 sar_mean=[-19.017623901367188, -12.662863731384277],
                                 sar_std=[2.1723601818084717, 1.8074454069137573]),
    'test': NormalizeTransform(sar=SAR,
                               sar_mean=[-19.03321647644043, -12.657920837402344],
                               sar_std=[2.542234420776367, 2.131223678588867])
}


train_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_train.h5', patch_size=PATCH_SIZE, stride=STRIDE,
                     transform=normalize_transforms[f'train{i}'], sar=SAR, row_col=RAW_COL)
     for i in range(1, 4)]
)

val_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_validation.h5', patch_size=PATCH_SIZE, stride=STRIDE,
                     transform=normalize_transforms[f'train{i}'], sar=SAR, row_col=RAW_COL)
     for i in range(1, 4)]
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = baselineUNet(in_channels=6 if SAR else 4, out_channels=1).to(device)

criterion = nn.MSELoss()

optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE,  weight_decay=L2_LAMDA)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)


best_val_loss = float('inf')
best_model_path = os.path.join(SAVE_SPACE, f'{MODEL_NAME}_best.pth')
final_model_path = os.path.join(SAVE_SPACE, f'{MODEL_NAME}.pth')


for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for batch_idx, (input_patch, label_patch) in enumerate(
            tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{NUM_EPOCHS}")):
        input_patch, label_patch = input_patch.to(device), label_patch.to(device)

        outputs = model(input_patch).squeeze().round().int()
        loss = criterion(outputs.float(), label_patch.float())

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

            outputs = model(input_patch).squeeze().round().int()  # Once: outputs = model(input_patch).squeeze()
            loss = criterion(outputs.float(), label_patch.float())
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

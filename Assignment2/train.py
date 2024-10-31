import torch
import torch.nn as nn
import torch.optim as optim
from dataset import SentinelDataset, NormalizeTransform
from torch.utils.data import DataLoader, ConcatDataset
from model import baselineUNet
from util.tool import seed
from tqdm import tqdm
import wandb

WANDB_KEY = '78ca1f862ad9d2da640d58d1d18e1162a9358659'
SEED = 42
SAR = True
PATCH_SIZE = 128
STRIDE = 64
BATCH_SIZE = 128
NUM_WORKERS = 10
NUM_EPOCHS = 100
LEARNING_RATE = 1e-3

wandb.login(key=WANDB_KEY)

wandb.init(project="baselineUnet", config={
    "learning_rate": LEARNING_RATE,
    "epochs": NUM_EPOCHS,
    "batch_size": BATCH_SIZE,
    "patch_size": PATCH_SIZE,
    "stride": STRIDE,
    "sar_included": SAR
})


seed(SEED) # Guarantee the reproductivity of deep learning algorithm

normalize_transform = NormalizeTransform(sar=SAR)

train_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_train.h5', patch_size=PATCH_SIZE, stride=STRIDE, transform=normalize_transform, sar=SAR)
     for i in range(1, 4)]
)

val_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_validation.h5', patch_size=PATCH_SIZE, stride=STRIDE, transform=normalize_transform, sar=SAR)
     for i in range(1, 4)]
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = baselineUNet(in_channels=6 if SAR else 4, out_channels=1).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

for epoch in range(NUM_EPOCHS):
    model.train()
    running_loss = 0.0

    for batch_idx, (input_patch, label_patch) in enumerate(tqdm(train_loader, desc=f"Training Epoch {epoch+1}/{NUM_EPOCHS}")):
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

    wandb.log({"Training Loss": train_loss, "Validation Loss": val_loss, "Epoch": epoch + 1})
    tqdm.write(f"Epoch [{epoch + 1}/{NUM_EPOCHS}], Training Loss: {train_loss}, Validation Loss: {val_loss}")

torch.save(model, "baselineUnet.pth")
wandb.save("baselineUnet.pth")
print("Training completed.")
wandb.finish()

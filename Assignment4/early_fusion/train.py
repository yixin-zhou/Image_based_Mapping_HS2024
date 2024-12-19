import h5py
import torch.nn as nn
from util.tools import load_params, seed, load_invalid_indices
from util.dw_type import DynamicWorldLabels
from model import CNNEarlyFusionNetMultiScale
import torch
from tqdm import tqdm
import os
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchmetrics.classification import MulticlassPrecision, MulticlassRecall, MulticlassF1Score
from dataset import EarlyFusionSentinelDataset
from util.visualization import visualize_loss_curve
import json

num_classes_main = len(DynamicWorldLabels)

# Load configuration
config = load_params()
# Extract model training parameters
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
device = config['device']

# wandb_config = {
#     "model": model_name,
#     'name': project_name,
#     "learning_rate": learning_rate,
#     "epochs": num_epochs,
#     "batch_size": batch_size,
#     "patch_size": patch_size,
#     "stride": stride,
#     'L2_lamda': l2_lambda,
#     "seed": seed
# }

seed(seeds)  # Set the seed fixed to ensure the reproduction of results

save_space = os.path.join('results', project_name)
os.makedirs(save_space, exist_ok=True)  # Create the save directory

# Create two blank list to store the train and validation loss
train_losses = []
val_losses = []
avg_f1s = []
avg_precisions = []
avg_recalls = []

# Load the invalid indices from txt files.
invalid_indices = load_invalid_indices(timestamp=project_timestamp)

train_handles = [h5py.File(f'data/reorganized_{project_timestamp}/train{i}_train_chunks_{project_timestamp}.h5')
                 for i in range(1, 4)]
val_handles = [h5py.File(f'data/reorganized_{project_timestamp}/train{i}_validation_chunks_{project_timestamp}.h5')
               for i in range(1, 4)]

train_dataset = ConcatDataset(
    EarlyFusionSentinelDataset(hdf5_handle=train_handles[i],
                              invalid_indices=invalid_indices[f'train{i + 1}_train'],
                              project_timestamp=project_timestamp)
    for i in range(3)
)
val_dataset = ConcatDataset(
    EarlyFusionSentinelDataset(hdf5_handle=val_handles[i],
                              invalid_indices=invalid_indices[f'train{i + 1}_validation'],
                              project_timestamp=project_timestamp)
    for i in range(3)
)

device = torch.device(device)  # Make sure all the implementations are carried out on GPU

model = CNNEarlyFusionNetMultiScale(num_classes=num_classes_main,
                           input_channels=project_timestamp * 6).to(device)

# Optimizer and loss function
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2_lambda)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.1)
criterion = nn.CrossEntropyLoss()

# Dataloader
train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

# Initialize metrics for validation
precision_metric = MulticlassPrecision(num_classes=num_classes_main, average="macro").to(device)
recall_metric = MulticlassRecall(num_classes=num_classes_main, average="macro").to(device)
f1_metric = MulticlassF1Score(num_classes=num_classes_main, average="macro").to(device)

best_val_loss = float('inf')
best_model_path = os.path.join(save_space, f'{project_name}_best.pth')
final_model_path = os.path.join(save_space, f'{project_name}.pth')

# Begin training
for epoch in range(num_epochs):
    model.train()
    running_train_loss = 0.0

    for batch_idx, (input_patch, dw_patch) in enumerate(
            tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{num_epochs}")):
        # Move data to device
        input_patch, dw_patch = (
            input_patch.to(device=device),
            dw_patch.to(device)
        )

        predictions = model(input_patch)  # [batch_size, H, W, num_classes]

        predictions = predictions.permute(0, 3, 1, 2)  # [batch_size, num_classes, H, W]
        loss = criterion(predictions, dw_patch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item()

    train_loss = running_train_loss / len(train_loader)

    model.eval()
    running_val_loss = 0.0
    precision_values, recall_values, f1_values = [], [], []

    with torch.no_grad():
        for batch_idx, (input_patch, dw_patch) in enumerate(
                tqdm(val_loader, desc=f"Evaluating Epoch {epoch + 1}/{num_epochs}")):
            input_patch, dw_patch = (
                input_patch.to(device=device),
                dw_patch.to(device)
            )

            # Forward pass
            predictions = model(input_patch)  # [batch_size, H, W, num_classes]

            # Compute validation loss
            predictions_for_loss = predictions.permute(0, 3, 1, 2)  # [batch_size, num_classes, H, W]
            val_loss = criterion(predictions_for_loss, dw_patch)
            running_val_loss += val_loss.item()

            # Compute validation metrics
            predicted_classes = predictions.argmax(dim=3)  # [batch_size, H, W]
            precision = precision_metric(predicted_classes, dw_patch)
            recall = recall_metric(predicted_classes, dw_patch)
            f1 = f1_metric(predicted_classes, dw_patch)

            precision_values.append(precision.item())
            recall_values.append(recall.item())
            f1_values.append(f1.item())

        val_loss = running_val_loss / len(val_loader)
        avg_precision = sum(precision_values) / len(precision_values)
        avg_recall = sum(recall_values) / len(recall_values)
        avg_f1 = sum(f1_values) / len(f1_values)
        scheduler.step(val_loss)

        tqdm.write(f"Epoch [{epoch + 1}/{num_epochs}], Training Loss: {train_loss}, Validation Loss: {val_loss}, "
                     f"Precision: {avg_precision}, Recall: {avg_recall}, F1: {avg_f1}")

        # Save losses for analysis
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        avg_precisions.append(avg_precision)
        avg_recalls.append(avg_recall)
        avg_f1s.append(avg_f1)

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_space, f'{project_name}_best_{epoch + 1}.pth'))
            print(f"Best model saved at epoch {epoch + 1} with Validation Loss: {val_loss}")
        else:
            torch.save(model.state_dict(), os.path.join(save_space, f'{project_name}_{epoch + 1}.pth'))

# Save final model
torch.save(model, final_model_path)
print("Training completed.")

visualize_loss_curve(train_losses=train_losses,
                     val_losses=val_losses,
                     title='',
                     savepath=os.path.join(save_space, 'loss_curve.png'))

print("train_losses:", train_losses)
print("val_losses:", val_losses)
print("avg_precisions:", avg_precisions)
print("avg_recalls:", avg_recalls)
print("avg_f1s:", avg_f1s)

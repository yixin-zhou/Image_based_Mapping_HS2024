import torch.nn as nn
import torch.optim as optim
from util.tools import load_params, seed, load_invalid_indices
from util.dw_type import DynamicWorldLabels
from model import SegNetMultiTask, DeepSegNetMultiTask, UNetBasic, DeepSegNet
import wandb
import torch
from tqdm import tqdm
import os
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from dataset import SentinelDataset
from util.visualization import visualize_loss_curve
import json

# Load configuration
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
num_epochs = config['epoch']  # Number of epochs
num_workers = config['num_workers']  # Number of workers for DataLoader
learning_rate = config['learning_rate']  # Learning rate for optimizer
l2_lambda = config['l2_lamda']  # L2 regularization (weight decay)
loss_weight = config['loss_weight']
device = config['device']

num_classes_main = len(DynamicWorldLabels)

# Initialize Wandb
wandb.login(key=wandb_key)

wandb_config = {
    "model": model_name,
    'name': project_name,
    "learning_rate": learning_rate,
    "epochs": num_epochs,
    "num_DW": num_classes_main,
    "batch_size": batch_size,
    "patch_size": patch_size,
    "stride": stride,
    'L2_lamda': l2_lambda,
    "seed": seed
}

wandb.init(project=model_name, name=project_name, config=wandb_config)

seed(seeds)  # Set the seed fixed to ensure the reproduction of results
save_space = os.path.join('results', model_name, project_name)
os.makedirs(save_space, exist_ok=True)  # Create the save directory

# Create two blank list to store the train and validation loss
train_losses = []
val_losses = []

# Load the invalid indices from txt files.
invalid_indices = load_invalid_indices()

train_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_train.h5',
                     patch_size=patch_size,
                     stride=stride,
                     month=month,
                     invalid_indices=invalid_indices[f'train{i}_train'][month])
     for i in range(1, 4)
     for month in month_list]
)

val_dataset = ConcatDataset(
    [SentinelDataset(filepath=f'data/train{i}_validation.h5',
                     patch_size=patch_size,
                     stride=stride,
                     month=month,
                     invalid_indices=invalid_indices[f'train{i}_validation'][month])
     for i in range(1, 4)
     for month in month_list]
)

device = torch.device(device)  # Make sure all the implementations are carried out on GPU
# model = SegNetMultiTask(num_classes_main=num_classes_main,
#                         num_classes_aux=2).to(device)

if project_name == 'DeepSegNet':
    model = DeepSegNetMultiTask(num_classes_main=num_classes_main,
                                num_classes_aux=2).to(device)
elif project_name == 'SegNet':
    model = SegNetMultiTask(num_classes_main=num_classes_main,
                            num_classes_aux=2).to(device)
elif project_name == 'DeepSeg':
    model = DeepSegNet(num_classes_main=num_classes_main).to(device)
elif project_name == 'Unet':
    model = UNetBasic(num_classes_main=num_classes_main,
                      num_classes_aux=2).to(device)
else:
    raise ValueError("Model should be 'DeepSegNet', 'SegNet', 'DeepSeg' or 'Unet'.")

# Optimizer and loss function
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2_lambda)
scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.1)
criterion_main = nn.CrossEntropyLoss()
criterion_aux = nn.CrossEntropyLoss()

# Dataloader
train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=False)

best_val_loss = float('inf')
best_model_path = os.path.join(save_space, f'{model_name}_{project_name}_best.pth')
final_model_path = os.path.join(save_space, f'{model_name}_{project_name}.pth')

# Begin training
for epoch in range(num_epochs):
    model.train()
    running_train_loss = 0.0

    for batch_idx, (input_patch, cloud_patch, dw_patch) in enumerate(
            tqdm(train_loader, desc=f"Training Epoch {epoch + 1}/{num_epochs}")):
        # Move data to device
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

        # Forward pass
        outputs = model(input_patch)
        main_output = outputs['main']
        aux_output = outputs['aux']

        # Compute loss
        loss_main = criterion_main(main_output, dw_patch)
        loss_aux = criterion_aux(aux_output, cloud_patch)
        loss = loss_main + loss_weight * loss_aux

        # # DeepSeg:
        # outputs = model(input_patch)
        # main_output = outputs['main']
        # loss = criterion_main(main_output, dw_patch)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item()

    train_loss = running_train_loss / len(train_loader)

    model.eval()
    running_val_loss = 0.0
    with torch.no_grad():
        for batch_idx, (input_patch, cloud_patch, dw_patch) in enumerate(
                tqdm(val_loader, desc=f"Evaluating Epoch {epoch + 1}/{num_epochs}")):
            input_patch, dw_patch, cloud_patch = (
                input_patch.to(dtype=torch.float32, device=device),
                dw_patch.to(device),
                cloud_patch.to(device)
            )

            assert torch.all((dw_patch >= 0) & (dw_patch < num_classes_main)), \
                f"dw_patch contains invalid values: {dw_patch.unique()}"

            assert torch.all((cloud_patch == 0) | (cloud_patch == 1)), \
                f"cloud_patch contains invalid values: {cloud_patch.unique()}"

            # Forward pass
            outputs = model(input_patch)
            main_output = outputs['main']
            aux_output = outputs['aux']

            # Compute loss
            loss_main = criterion_main(main_output, dw_patch)
            loss_aux = criterion_aux(aux_output, cloud_patch)
            val_loss = loss_main + loss_weight * loss_aux

            # # DeepSeg:
            # outputs = model(input_patch)
            # main_output = outputs['main']
            # val_loss = criterion_main(main_output, dw_patch)

            # Accumulate validation loss
            running_val_loss += val_loss.item()

    # Calculate average validation loss
    val_loss = running_val_loss / len(val_loader)
    scheduler.step(val_loss)

    # Log losses to wandb
    wandb.log({"Training Loss": train_loss, "Validation Loss": val_loss, "Epoch": epoch + 1})
    tqdm.write(f"Epoch [{epoch + 1}/{num_epochs}], Training Loss: {train_loss}, Validation Loss: {val_loss}")

    # Save losses for analysis
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)
        print(f"Best model saved at epoch {epoch + 1} with Validation Loss: {val_loss}")

# Save final model
torch.save(model.state_dict(), final_model_path)
print("Training completed.")
wandb.finish()

visualize_loss_curve(train_losses=train_losses,
                     val_losses=val_losses,
                     title='',
                     savepath=os.path.join(save_space, 'loss_curve.png'))

config_savepath = os.path.join(save_space, 'config.json')

with open(config_savepath, "w") as json_file:
    json.dump(config, json_file, indent=4)
    print(f'The config information has been saved to {config_savepath}')

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, random_split
from util.model import FCN, UNet
from util.dataset import BasicDataset

def main():
    train_modes = {'baseline_4channels': 0, 'baseline_6channels': 1, 'DNN_4channels': 2, 'DNN_6channels': 3}
    train_mode_num = ... ###

    if train_mode_num ==0:
        in_channels = 4
        model = FCN(in_channels, 1)
    elif train_mode_num == 1:
        in_channels = 6
        model = FCN(in_channels, 1)
    elif train_mode_num == 2:
        in_channels = 4
        model = UNet(in_channels, 1)
    elif train_mode_num == 3:
        in_channels = 6
        model = UNet(in_channels, 1)

    # create datasets and split into training and validation sets
    dataset = BasicDataset(images_dir='...', CHs_dir='...')

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    # create dataloaders
    train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    # define loss function, optimizer, and learning rate scheduler
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    # train the model
    for epoch in range(100):
        model.train()
        epoch_loss = 0

        for i, (img_patch, CH_patch) in enumerate(train_dataloader):
            img_patch = img_patch.to(device)
            CH_patch = CH_patch.to(device)

            output = model(img_patch)
            loss = criterion(output, CH_patch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        print(f'Epoch {epoch+1}, Loss: {epoch_loss/len(train_dataloader)}')

        if (epoch+1) % 10 == 0:
            model.eval()
            val_loss = 0

            with torch.no_grad():
                for i, (img_patch, CH_patch) in enumerate(val_dataloader):
                    img_patch = img_patch.to(device)
                    CH_patch = CH_patch.to(device)

                    output = model(img_patch)
                    loss = criterion(output, CH_patch)

                    val_loss += loss.item()

            print(f'Validation Loss: {val_loss/len(val_dataloader)}')

        # save the model with the best validation loss
        if epoch == 0:
            best_val_loss = val_loss
        elif val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f'best_model_epoch{epoch+1}.pth')

    # save the final model
    torch.save(model.state_dict(), 'final_model.pth')

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    main()
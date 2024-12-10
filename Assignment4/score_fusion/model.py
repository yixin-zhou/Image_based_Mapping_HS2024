import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN3DLateFusionNet(nn.Module):
    def __init__(self, num_classes, embed_dim, time_steps):
        super(CNN3DLateFusionNet, self).__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.time_steps = time_steps

        self.conv3d = nn.Sequential(
            nn.Conv3d(embed_dim, 32, kernel_size=(time_steps, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, kernel_size=(1, 3, 3), padding=(0, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )

        self.residual = nn.Sequential(
            nn.Conv3d(embed_dim, 64, kernel_size=(time_steps, 1, 1), padding=(0, 0, 0)),
            nn.BatchNorm3d(64)
        )

        self.conv2d = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True)
        )

        self.fc = nn.Conv2d(8, num_classes, kernel_size=1)

    def forward(self, embedded_input):
        residual = self.residual(embedded_input)
        x = self.conv3d(embedded_input) + residual 
        x = x.squeeze(2) 

        x = self.conv2d(x)
        x = self.fc(x)

        x = x.permute(0, 2, 3, 1)
        return x

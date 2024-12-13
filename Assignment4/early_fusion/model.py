import torch
import torch.nn as nn

class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleConv, self).__init__()
        self.conv_3x3 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv_5x5 = nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2)
        self.conv_7x7 = nn.Conv2d(in_channels, out_channels, kernel_size=7, padding=3)
        self.conv_1x1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out_3x3 = self.relu(self.conv_3x3(x)) # [batch_size, 16, H, W]
        out_5x5 = self.relu(self.conv_5x5(x)) # [batch_size, 16, H, W]
        out_7x7 = self.relu(self.conv_7x7(x)) # [batch_size, 16, H, W]
        out_1x1 = self.relu(self.conv_1x1(x)) # [batch_size, 16, H, W]

        out = out_3x3 + out_5x5 + out_7x7 + out_1x1
        return out


class CNNEarlyFusionNetMultiScale(nn.Module):
    def __init__(self, num_classes, input_channels):
        super(CNNEarlyFusionNetMultiScale, self).__init__()

        self.num_classes = num_classes
        self.input_channels = input_channels

        self.multi_scale = MultiScaleConv(input_channels, 16)

        self.conv2d = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1), # [batch_size, 32, H, W]
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1), # [batch_size, 16, H, W]
            nn.ReLU(inplace=True)
        )

        self.residual = nn.Conv2d(input_channels, 16, kernel_size=1)

        self.fc = nn.Conv2d(16, num_classes, kernel_size=1) # [batch_size, num_classes, H, W]

    def forward(self, x):
        residual = self.residual(x)

        x = self.multi_scale(x)

        x = self.conv2d(x) + residual

        x = self.fc(x)

        x = x.permute(0, 2, 3, 1) # [batch_size, H,  W, num_clases]
        return x



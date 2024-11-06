import torch
import torch.nn as nn
import torch.nn.functional as F


class baselineUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1):
        super(baselineUNet, self).__init__()

        # Encoder
        self.enc_conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.enc_bn1 = nn.BatchNorm2d(64)
        self.enc_conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.enc_bn2 = nn.BatchNorm2d(128)

        # Pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck_conv = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bottleneck_bn = nn.BatchNorm2d(256)

        # Decoder
        self.upconv1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_conv1 = nn.Conv2d(128 + 128, 128, kernel_size=3, padding=1)
        self.dec_bn1 = nn.BatchNorm2d(128)

        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_conv2 = nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1)
        self.dec_bn2 = nn.BatchNorm2d(64)

        # Output layer
        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = F.relu(self.enc_bn1(self.enc_conv1(x)))
        e2 = F.relu(self.enc_bn2(self.enc_conv2(self.pool(e1))))

        # Bottleneck
        b = F.relu(self.bottleneck_bn(self.bottleneck_conv(self.pool(e2))))

        # Decoder
        d1 = self.upconv1(b)
        d1 = torch.cat((d1, e2), dim=1)
        d1 = F.relu(self.dec_bn1(self.dec_conv1(d1)))

        d2 = self.upconv2(d1)
        d2 = torch.cat((d2, e1), dim=1)
        d2 = F.relu(self.dec_bn2(self.dec_conv2(d2)))

        # Output layer
        out = self.out_conv(d2)

        return out


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(channels, channels // reduction, bias=False)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(channels // reduction, channels, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.global_avg_pool(x).view(b, c)
        y = self.relu(self.fc1(y))
        y = self.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y

class ImprovedUNet(nn.Module):
    def __init__(self, in_channels=4, out_channels=1):
        super(ImprovedUNet, self).__init__()

        # Encoder with SE blocks and residual connections
        self.enc_conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.enc_bn1 = nn.BatchNorm2d(64)
        self.se_block1 = SEBlock(64)

        self.enc_conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.enc_bn2 = nn.BatchNorm2d(128)
        self.se_block2 = SEBlock(128)

        # Pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck_conv = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bottleneck_bn = nn.BatchNorm2d(256)

        # Decoder with residual connections
        self.upconv1 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_conv1 = nn.Conv2d(128 + 128, 128, kernel_size=3, padding=1)
        self.dec_bn1 = nn.BatchNorm2d(128)

        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_conv2 = nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1)
        self.dec_bn2 = nn.BatchNorm2d(64)

        # Output layer
        self.out_conv = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        # Encoder with SE blocks and residual connections
        e1 = F.relu(self.enc_bn1(self.enc_conv1(x)))
        e1_se = self.se_block1(e1)
        e1 = e1 + e1_se  # Residual connection for encoder layer 1

        e2 = F.relu(self.enc_bn2(self.enc_conv2(self.pool(e1))))
        e2_se = self.se_block2(e2)
        e2 = e2 + e2_se  # Residual connection for encoder layer 2

        # Bottleneck
        b = F.relu(self.bottleneck_bn(self.bottleneck_conv(self.pool(e2))))

        # Decoder with residual connections
        d1 = self.upconv1(b)
        d1 = torch.cat((d1, e2), dim=1)
        d1 = F.relu(self.dec_bn1(self.dec_conv1(d1)))
        d1 = d1 + self.upconv1(b)  # Residual connection for decoder layer 1

        d2 = self.upconv2(d1)
        d2 = torch.cat((d2, e1), dim=1)
        d2 = F.relu(self.dec_bn2(self.dec_conv2(d2)))
        d2 = d2 + self.upconv2(d1)  # Residual connection for decoder layer 2

        # Output layer
        out = self.out_conv(d2)
        return out
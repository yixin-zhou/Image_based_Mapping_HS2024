import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """
    Convolution 3*3 -> BatchNorm -> ReLU -> Convolution 3*3 -> BatchNorm -> ReLU
    """
    def __init__(self, in_channels, mid_channels, out_channels):
        super(DoubleConv, self).__init__()

        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.double_conv(x)
     
class UpsampleCat(nn.Module):
    """
    Upsample by bilinear interpolation -> Concatenate
    """
    def __init__(self, in_channels, out_channels):
        super(UpsampleCat, self).__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x1, x2):
        x1 = self.upsample(x1)
        x = torch.cat([x2, x1], dim=1)
        return x
    
class UNet_paper(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UNet_paper, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.inc = DoubleConv(in_channels, 64, 64)
        self.down1 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(64, 128, 128)
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(128, 256, 256)
        )
        self.down3 = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(256, 512, 512)
        )

        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(512, 512, 512)
        )

        self.up1 = UpsampleCat(512, 512)
        self.upConv1 = DoubleConv(1024, 512, 256)
        self.up2 = UpsampleCat(256, 256)
        self.upConv2 = DoubleConv(512, 256, 128)
        self.up3 = UpsampleCat(128, 128)
        self.upConv3 = DoubleConv(256, 128, 64)
        self.up4 = UpsampleCat(64, 64)
        self.outc = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1)
        )

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.bottleneck(x4)

        x = self.up1(x5, x4)
        x = self.upConv1(x)
        x = self.up2(x, x3)
        x = self.upConv2(x)
        x = self.up3(x, x2)
        x = self.upConv3(x)
        x = self.up4(x, x1)
        x = self.outc(x)
        return x

        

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





#Baseline CNN Model
class BaselineCNN(nn.Module):
    def __init__(self, in_channels=6, num_blocks=1, filters=64, out_channels=1):
        super(BaselineCNN, self).__init__()
        
        # Entry Block
        self.entry_block = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(filters),
            nn.ReLU(inplace=True)
        )
        
        # Middle Convolution Blocks
        self.blocks = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(filters, filters, kernel_size=3, padding=1),
                nn.BatchNorm2d(filters),
                nn.ReLU(inplace=True)
            ) for _ in range(num_blocks)
        ])
        
        # Output Layer
        self.output_layer = nn.Conv2d(filters, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.entry_block(x)
        x = self.blocks(x)
        x = self.output_layer(x)
        return x





#Improved CNN Model
class ImprovedCNN(nn.Module):
    def __init__(self, in_channels=8, num_blocks=4, filters=64, out_channels=1):
        super(ImprovedCNN, self).__init__()
        
        # Entry Block
        self.entry_block = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(filters),
            nn.ReLU(inplace=True)
        )
        
        # Middle Convolution Blocks
        self.blocks = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(filters, filters, kernel_size=3, padding=1),
                nn.BatchNorm2d(filters),
                nn.ReLU(inplace=True)
            ) for _ in range(num_blocks)
        ])
        
        # Output Layer
        self.output_layer = nn.Conv2d(filters, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.entry_block(x)
        x = self.blocks(x)
        x = self.output_layer(x)
        return x






#Improved CNN model-2 (The results were not good here)
class ImprovedCNN(nn.Module):
    def __init__(self, in_channels=8, num_blocks=5, filters=128, out_channels=1, dropout_prob=0.3):
        super(ImprovedCNN, self).__init__()

        # Entry Block
        self.entry_block = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(filters),
            nn.ReLU(inplace=True)
        )

        # Middle Convolution Blocks with Residual Connections
        self.blocks = nn.ModuleList([
            ResidualBlock(filters, dropout_prob=dropout_prob)
            for _ in range(num_blocks)
        ])

        # Output Layer
        self.output_layer = nn.Conv2d(filters, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.entry_block(x)
        for i, block in enumerate(self.blocks):
            x = block(x)  # Apply each residual block
        x = self.output_layer(x)
        return x


class ResidualBlock(nn.Module):
    def __init__(self, channels, dropout_prob=0.3):
        super(ResidualBlock, self).__init__()
        
        self.conv_block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        residual = x
        x = self.conv_block(x)
        x += residual  # Adding the residual connection
        return nn.ReLU(inplace=True)(x)  # Activation after adding residual
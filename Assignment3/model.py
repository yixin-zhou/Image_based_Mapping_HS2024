import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.segmentation as models
from torchvision.models.segmentation import deeplabv3_resnet50
from torchvision.models.segmentation.deeplabv3 import DeepLabHead

class SegNetMultiTask(nn.Module):
    def __init__(self, in_channels=6, num_classes_main=8, num_classes_aux=2):
        super(SegNetMultiTask, self).__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.main_decoder = nn.Sequential(
            nn.Conv2d(64, num_classes_main, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

        self.aux_decoder = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, num_classes_aux, kernel_size=1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

    def forward(self, x):
        features = self.encoder(x)
        main_output = self.main_decoder(features)
        aux_output = self.aux_decoder(features)

        return {"main": main_output, "aux": aux_output}


class DeepSegNetMultiTask(nn.Module):
    def __init__(self, in_channels=6, num_classes_main=8, num_classes_aux=2):
        super(DeepSegNetMultiTask, self).__init__()

        # Encoder layers
        self.encoder1 = self._encoder_block(in_channels, 64)
        self.encoder2 = self._encoder_block(64, 128)
        self.encoder3 = self._encoder_block(128, 256)
        self.encoder4 = self._encoder_block(256, 512)

        # Decoder layers for main task
        self.main_decoder4 = self._decoder_block(512, 256)
        self.main_decoder3 = self._decoder_block(256, 128)
        self.main_decoder2 = self._decoder_block(128, 64)
        self.main_decoder1 = nn.Sequential(
            nn.Conv2d(64, num_classes_main, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

        # Decoder layers for auxiliary task
        self.aux_decoder4 = self._decoder_block(512, 256)
        self.aux_decoder3 = self._decoder_block(256, 128)
        self.aux_decoder2 = self._decoder_block(128, 64)
        self.aux_decoder1 = nn.Sequential(
            nn.Conv2d(64, num_classes_aux, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

    def _encoder_block(self, in_channels, out_channels):
        """Helper function to create an encoder block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def _decoder_block(self, in_channels, out_channels):
        """Helper function to create a decoder block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

    def forward(self, x):
        # Encoder
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(enc1)
        enc3 = self.encoder3(enc2)
        enc4 = self.encoder4(enc3)

        # Main decoder with skip connections
        main_dec4 = self.main_decoder4(enc4)
        main_dec3 = self.main_decoder3(main_dec4 + enc3)
        main_dec2 = self.main_decoder2(main_dec3 + enc2)
        main_output = self.main_decoder1(main_dec2 + enc1)

        # Auxiliary decoder with skip connections
        aux_dec4 = self.aux_decoder4(enc4)
        aux_dec3 = self.aux_decoder3(aux_dec4 + enc3)
        aux_dec2 = self.aux_decoder2(aux_dec3 + enc2)
        aux_output = self.aux_decoder1(aux_dec2 + enc1)

        return {"main": main_output, "aux": aux_output}


class DeepSegNet(nn.Module):
    def __init__(self, in_channels=6, num_classes_main=8):
        super(DeepSegNet, self).__init__()

        # Encoder layers
        self.encoder1 = self._encoder_block(in_channels, 64)
        self.encoder2 = self._encoder_block(64, 128)
        self.encoder3 = self._encoder_block(128, 256)
        self.encoder4 = self._encoder_block(256, 512)

        # Decoder layers for main task
        self.main_decoder4 = self._decoder_block(512, 256)
        self.main_decoder3 = self._decoder_block(256, 128)
        self.main_decoder2 = self._decoder_block(128, 64)
        self.main_decoder1 = nn.Sequential(
            nn.Conv2d(64, num_classes_main, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

        # Decoder layers for auxiliary task
        self.aux_decoder4 = self._decoder_block(512, 256)
        self.aux_decoder3 = self._decoder_block(256, 128)
        self.aux_decoder2 = self._decoder_block(128, 64)
        self.aux_decoder1 = nn.Sequential(
            nn.Conv2d(64, num_classes_aux, kernel_size=3, padding=1),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

    def _encoder_block(self, in_channels, out_channels):
        """Helper function to create an encoder block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def _decoder_block(self, in_channels, out_channels):
        """Helper function to create a decoder block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        )

    def forward(self, x):
        # Encoder
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(enc1)
        enc3 = self.encoder3(enc2)
        enc4 = self.encoder4(enc3)

        # Main decoder with skip connections
        main_dec4 = self.main_decoder4(enc4)
        main_dec3 = self.main_decoder3(main_dec4 + enc3)
        main_dec2 = self.main_decoder2(main_dec3 + enc2)
        main_output = self.main_decoder1(main_dec2 + enc1)

        return {"main": main_output}


class UNetBasic(nn.Module):
    def __init__(self, in_channels=6, num_classes_main=8, num_classes_aux=2):
        super(UNetBasic, self).__init__()

        # Encoder
        self.enc_conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.enc_bn1 = nn.BatchNorm2d(64)
        self.enc_conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.enc_bn2 = nn.BatchNorm2d(128)
        self.enc_conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.enc_bn3 = nn.BatchNorm2d(256)

        # Pooling
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck_conv1 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.bottleneck_bn1 = nn.BatchNorm2d(512)
        self.bottleneck_conv2 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.bottleneck_bn2 = nn.BatchNorm2d(512)

        # Decoder
        self.upconv1 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec_conv1 = nn.Conv2d(256 + 256, 256, kernel_size=3, padding=1)
        self.dec_bn1 = nn.BatchNorm2d(256)

        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec_conv2 = nn.Conv2d(128 + 128, 128, kernel_size=3, padding=1)
        self.dec_bn2 = nn.BatchNorm2d(128)

        self.upconv3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec_conv3 = nn.Conv2d(64 + 64, 64, kernel_size=3, padding=1)
        self.dec_bn3 = nn.BatchNorm2d(64)

        # Output layers
        self.main_out_conv = nn.Conv2d(64, num_classes_main, kernel_size=1)
        self.aux_out_conv = nn.Conv2d(128, num_classes_aux, kernel_size=1)  # Auxiliary output from decoder level 2

    def forward(self, x):
        # Encoder
        e1 = F.relu(self.enc_bn1(self.enc_conv1(x)))
        e2 = F.relu(self.enc_bn2(self.enc_conv2(self.pool(e1))))
        e3 = F.relu(self.enc_bn3(self.enc_conv3(self.pool(e2))))

        # Bottleneck
        b = F.relu(self.bottleneck_bn1(self.bottleneck_conv1(self.pool(e3))))
        b = F.relu(self.bottleneck_bn2(self.bottleneck_conv2(b)))

        # Decoder
        d1 = self.upconv1(b)
        d1 = torch.cat((d1, e3), dim=1)
        d1 = F.relu(self.dec_bn1(self.dec_conv1(d1)))

        d2 = self.upconv2(d1)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = F.relu(self.dec_bn2(self.dec_conv2(d2)))

        d3 = self.upconv3(d2)
        d3 = torch.cat((d3, e1), dim=1)
        d3 = F.relu(self.dec_bn3(self.dec_conv3(d3)))

        # Main output (Dynamic World classification)
        main_output = self.main_out_conv(d3)

        # Auxiliary output (Cloud mask)
        aux_output = torch.sigmoid(self.aux_out_conv(d2))
        aux_output = F.interpolate(aux_output, size=x.shape[2:], mode="bilinear", align_corners=False)


        return {"main": main_output, "aux": aux_output}

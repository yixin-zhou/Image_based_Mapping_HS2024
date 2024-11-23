import torch
import torch.nn as nn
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
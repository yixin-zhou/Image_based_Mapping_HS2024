import torch
import torch.nn as nn
import torchvision.models.segmentation as models
from torchvision.models.segmentation import deeplabv3_resnet50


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




class DeepLabV3MultiTask(nn.Module):
    def __init__(self, in_channels=6, num_classes_main=8, num_classes_aux=2):
        super(DeepLabV3MultiTask, self).__init__()

        self.deeplab = deeplabv3_resnet50(weights="DEFAULT")

        old_conv1 = self.deeplab.backbone.conv1
        self.deeplab.backbone.conv1 = nn.Conv2d(
            in_channels,
            old_conv1.out_channels,
            kernel_size=old_conv1.kernel_size,
            stride=old_conv1.stride,
            padding=old_conv1.padding,
            bias=old_conv1.bias is not None,
        )

        with torch.no_grad():
            self.deeplab.backbone.conv1.weight[:, :3, :, :] = old_conv1.weight
            self.deeplab.backbone.conv1.weight[:, 3:, :, :] = old_conv1.weight[:, :3, :, :]

        self.deeplab.classifier[4] = nn.Conv2d(256, num_classes_main, kernel_size=1)

        self.aux_classifier = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, num_classes_aux, kernel_size=1),
        )

    def forward(self, x):
        features = self.deeplab.backbone(x)
        main_output = self.deeplab.classifier(features["out"])
        aux_output = self.aux_classifier(features["out"])
        return {"main": main_output, "aux": aux_output}
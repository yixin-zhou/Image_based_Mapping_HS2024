import torch
import torch.nn as nn
import torchvision.models.segmentation as models


class DeepLabV3MultiTask(nn.Module):
    def __init__(self, num_classes_main=10, num_classes_aux=2, backbone='resnet50', pretrained=True):
        super(DeepLabV3MultiTask, self).__init__()

        # Load pretrained DeepLabV3
        if backbone == 'resnet50':
            self.deeplab = models.deeplabv3_resnet50(pretrained=pretrained)
        elif backbone == 'resnet101':
            self.deeplab = models.deeplabv3_resnet101(pretrained=pretrained)
        else:
            raise ValueError("Backbone must be 'resnet50' or 'resnet101'")

        # Replace classifier head for the main task
        self.deeplab.classifier[4] = nn.Conv2d(256, num_classes_main, kernel_size=1)

        # Add auxiliary head for the auxiliary task
        self.aux_classifier = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, num_classes_aux, kernel_size=1)
        )

    def forward(self, x):
        # Forward through DeepLabV3
        features = self.deeplab.backbone(x)['out']  # Extract features from the backbone
        main_output = self.deeplab.classifier(features)  # Main task head
        aux_output = self.aux_classifier(features)  # Auxiliary task head

        return {'main': main_output, 'aux': aux_output}
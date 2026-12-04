"""GPU image classifiers and the identical inference preprocessing contract."""
import torch
from torch import nn
from torch.nn import functional as F


class ExpressionCNN(nn.Module):
    def __init__(self, architecture, pretrained=True):
        super().__init__()
        from torchvision import models
        if architecture == "resnet18":
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 8)
        elif architecture == "mobilenet_v3_small":
            self.backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
            self.backbone.classifier[-1] = nn.Linear(self.backbone.classifier[-1].in_features, 8)
        else:
            raise ValueError("Unsupported image architecture")
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, grey):
        x = grey.float()/255.
        x = F.interpolate(x, size=(112, 112), mode="bilinear", align_corners=False)
        if self.training:
            count = x.shape[0]
            flip = torch.rand(count, 1, 1, 1, device=x.device) < .5
            x = torch.where(flip, x.flip(-1), x)
            angle = (torch.rand(count, device=x.device)-.5)*.35
            scale = .94+.12*torch.rand(count, device=x.device)
            theta = torch.zeros(count, 2, 3, device=x.device, dtype=torch.float32)
            theta[:, 0, 0], theta[:, 1, 1] = torch.cos(angle)*scale, torch.cos(angle)*scale
            theta[:, 0, 1], theta[:, 1, 0] = -torch.sin(angle)*scale, torch.sin(angle)*scale
            theta[:, :, 2] = (torch.rand(count, 2, device=x.device)-.5)*.10
            grid = F.affine_grid(theta, x.shape, align_corners=False)
            x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
            x = (x*(.85+.30*torch.rand(count, 1, 1, 1, device=x.device))).clamp(0, 1)
        x = x.repeat(1, 3, 1, 1)
        return self.backbone((x-self.mean)/self.std)


class InferenceEnsemble(nn.Module):
    def __init__(self, first, second, weight, first_temperature=1., second_temperature=1.):
        super().__init__()
        self.first, self.second = first, second
        self.weight = float(weight)
        self.first_temperature, self.second_temperature = float(first_temperature), float(second_temperature)

    def forward(self, grey):
        return self.weight*torch.softmax(self.first(grey)/self.first_temperature, dim=1)+(1-self.weight)*torch.softmax(self.second(grey)/self.second_temperature, dim=1)

"""ResNet-20 (He et al., 2016, Sec. 4.2: the CIFAR-10 network with n = 3, 0.27M parameters).

The paper only says "a randomly initialized ResNet-20".  We use the standard CIFAR ResNet-20:
3x3 conv (16) -> 3 stages of 3 basic blocks with 16 / 32 / 64 filters (stride 2 at the start of
stages 2 and 3) -> global average pooling -> linear.  Shortcuts are "option A" (identity with
zero-padded channels and stride-2 subsampling), as in the original paper; this is our choice (C7).
Kaiming-normal initialisation of conv and linear weights.

`features(x)` returns the 64-d globally pooled output of the last convolutional stage: this is
both the "final convolutional layer" (Sec. 4.2) and the "penultimate layer" (App. B.2) that the
logistic regression decodes from.  Because of the global pooling the network accepts the 64 x 32
Dominoes images unchanged.
"""
import torch.nn as nn
import torch.nn.functional as F


class _ShortcutA(nn.Module):
    def __init__(self, planes):
        super().__init__()
        self.pad = planes // 4

    def forward(self, x):
        return F.pad(x[:, :, ::2, ::2], (0, 0, 0, 0, self.pad, self.pad))


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = _ShortcutA(planes) if (stride != 1 or in_planes != planes) else nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet20(nn.Module):
    feature_dim = 64

    def __init__(self, num_classes=2, n=3):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        layers, in_planes = [], 16
        for planes, stride in ((16, 1), (32, 2), (64, 2)):
            for i in range(n):
                layers.append(BasicBlock(in_planes, planes, stride if i == 0 else 1))
                in_planes = planes
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)

    def features(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layers(out)
        return F.adaptive_avg_pool2d(out, 1).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))

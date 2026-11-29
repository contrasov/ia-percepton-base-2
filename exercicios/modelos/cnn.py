"""CNN própria do PP02, com camadas convolucionais e pooling global."""

import torch
from torch import nn
from torch.nn import functional as F


class CNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 12, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(12, 20, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(20, 40, kernel_size=3, stride=1, padding=1)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.output = nn.Linear(40, 10)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))  # 1 x 28 x 28 -> 12 x 14 x 14
        x = self.pool2(F.relu(self.conv2(x)))  # 12 x 14 x 14 -> 20 x 7 x 7
        x = F.relu(self.conv3(x))              # 20 x 7 x 7 -> 40 x 7 x 7
        x = self.global_pool(x)                # 40 x 7 x 7 -> 40 x 1 x 1
        x = torch.flatten(x, start_dim=1)      # 40 x 1 x 1 -> 40
        return self.output(x)                  # 40 -> 10 logits

    def quantidade_parametros(self):
        """Retorna o total de parâmetros treináveis."""
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

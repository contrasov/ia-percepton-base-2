"""LeNet-5 adaptada para classificação do MNIST."""

import torch
from torch import nn


class LeNet5(nn.Module):
    """LeNet-5 com conexões densas em C3 e saída linear de dez classes."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0)
        self.pool4 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv5 = nn.Conv2d(16, 120, kernel_size=5, stride=1, padding=0)
        self.fc6 = nn.Linear(120, 84)
        self.output = nn.Linear(84, 10)
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.tanh(self.conv1(x))       # 1 x 32 x 32 -> 6 x 28 x 28
        x = self.pool2(x)                  # 6 x 28 x 28 -> 6 x 14 x 14
        x = self.tanh(self.conv3(x))       # 6 x 14 x 14 -> 16 x 10 x 10
        x = self.pool4(x)                  # 16 x 10 x 10 -> 16 x 5 x 5
        x = self.tanh(self.conv5(x))       # 16 x 5 x 5 -> 120 x 1 x 1
        x = torch.flatten(x, start_dim=1)  # 120 x 1 x 1 -> 120
        x = self.tanh(self.fc6(x))         # 120 -> 84
        return self.output(x)              # 84 -> 10 logits

    def quantidade_parametros(self):
        """Retorna o total de parâmetros treináveis."""
        return sum(param.numel() for param in self.parameters() if param.requires_grad)

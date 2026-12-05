"""Compact (~50K params) 3-layer CNN for classifying card icons from blank weights."""

import torch
import torch.nn as nn


class CardClassifierCNN(nn.Module):
    def __init__(self, num_classes: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),   # -> [B, 16, 20, 16]
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # -> [B, 32, 10, 8]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # -> [B, 64, 5, 4]
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = CardClassifierCNN(num_classes=128)
    print(f"CardClassifierCNN params: {m.count_parameters():,}")
    out = m(torch.zeros(1, 3, 40, 32))
    print(f"Output shape: {tuple(out.shape)}")

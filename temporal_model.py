"""V3: preserve the learned classifier and learn a temporal residual."""
import torch
from torch import nn
from trained_models.train_model import SignModel


class TemporalSignModel(nn.Module):
    architecture = 'temporal_residual_v3'

    def __init__(self, input_size, classes):
        super().__init__()
        self.baseline = SignModel(input_size, classes)
        self.projection = nn.Sequential(nn.LayerNorm(input_size), nn.Linear(input_size, 96), nn.GELU())
        self.temporal = nn.GRU(96, 96, batch_first=True, bidirectional=True)
        self.attention = nn.Linear(192, 1)
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Dropout(.2), nn.Linear(192, classes))
        # Migration reproduces the parent exactly until training changes weights.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        sequence, _ = self.temporal(self.projection(x))
        weights = self.attention(sequence).softmax(dim=1)
        return self.baseline(x) + self.head((sequence * weights).sum(dim=1))

    def configure_training(self, replay):
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(replay or not name.startswith('baseline.')
                                     or name.startswith('baseline.layers.8.'))

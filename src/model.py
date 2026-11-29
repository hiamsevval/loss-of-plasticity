
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Fully connected network for Online Permuted MNIST."""

    def __init__(
        self,
        input_size=784,
        hidden_size=2000,
        num_hidden_layers=3,
        num_classes=10,
    ):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_classes = num_classes

        if hidden_size < 1 or num_hidden_layers < 1:
            raise ValueError(
                "Hidden size and number of hidden layers "
                "must be positive."
            )

        self.hidden_layers = nn.ModuleList()

        in_features = input_size

        for _ in range(num_hidden_layers):
            layer = nn.Linear(in_features, hidden_size)

            self.hidden_layers.append(layer)

            in_features = hidden_size

        self.output_layer = nn.Linear(
            hidden_size,
            num_classes,
        )

        self.initialize_weights()

    def initialize_weights(self):
        """Initialize network weights."""

        for layer in self.hidden_layers:
            nn.init.kaiming_uniform_(
                layer.weight,
                nonlinearity="relu",
            )

            nn.init.zeros_(layer.bias)

        nn.init.xavier_uniform_(
            self.output_layer.weight
        )

        nn.init.zeros_(self.output_layer.bias)

    def forward(self, x, return_activations=False):
        """Compute logits and optionally hidden activations."""

        activations = []

        for layer in self.hidden_layers:
            x = F.relu(layer(x))

            if return_activations:
                activations.append(x)

        logits = self.output_layer(x)

        if return_activations:
            return logits, activations

        return logits

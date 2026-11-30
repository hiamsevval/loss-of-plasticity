
import math

import torch


class ContinualBackprop:
    """Selective neuron replacement for continual learning."""

    def __init__(
        self,
        model,
        replacement_rate=1e-4,
        decay_rate=0.99,
        maturity_threshold=100,
        seed=42,
    ):
        if not 0 <= replacement_rate <= 1:
            raise ValueError("Invalid replacement rate.")

        if not 0 <= decay_rate < 1:
            raise ValueError("Invalid decay rate.")

        if maturity_threshold < 0:
            raise ValueError("Invalid maturity threshold.")

        self.model = model

        self.replacement_rate = replacement_rate
        self.decay_rate = decay_rate
        self.maturity_threshold = maturity_threshold

        self.device = next(model.parameters()).device

        # Separate RNG for neuron replacement.
        self.generator = torch.Generator(
            device=self.device
        )

        self.generator.manual_seed(seed)

        # State for each hidden layer.
        self.utilities = []
        self.ages = []
        self.replacement_budgets = []
        self.total_replacements = []

        for layer in model.hidden_layers:
            width = layer.out_features

            self.utilities.append(
                torch.zeros(width, device=self.device)
            )

            self.ages.append(
                torch.zeros(
                    width,
                    dtype=torch.long,
                    device=self.device,
                )
            )

            self.replacement_budgets.append(0.0)

            self.total_replacements.append(0)

    def _get_next_layer(self, layer_index):
        """Return the layer consuming these activations."""

        if layer_index + 1 < len(self.model.hidden_layers):
            return self.model.hidden_layers[layer_index + 1]

        return self.model.output_layer

    @torch.no_grad()
    def _update_utility(self, layer_index, activation):
        """Update age and contribution utility."""

        next_layer = self._get_next_layer(layer_index)

        self.ages[layer_index].add_(1)

        mean_activation = (
            activation.detach().abs().mean(dim=0)
        )

        outgoing_magnitude = (
            next_layer.weight.abs().sum(dim=0)
        )

        contribution = (
            mean_activation * outgoing_magnitude
        )

        utility = self.utilities[layer_index]

        utility.mul_(self.decay_rate)

        utility.add_(
            contribution,
            alpha=1 - self.decay_rate,
        )

    @torch.no_grad()
    def _replace_neurons(self, layer_index, indices):
        """Reinitialize selected hidden neurons."""

        layer = self.model.hidden_layers[layer_index]

        next_layer = self._get_next_layer(layer_index)

        num_neurons = indices.numel()

        if num_neurons == 0:
            return

        # Kaiming uniform initialization for ReLU.
        fan_in = layer.in_features

        bound = math.sqrt(6.0 / fan_in)

        new_weights = torch.empty(
            num_neurons,
            fan_in,
            device=self.device,
            dtype=layer.weight.dtype,
        )

        new_weights.uniform_(
            -bound,
            bound,
            generator=self.generator,
        )

        # Reset incoming weights.
        layer.weight[indices, :] = new_weights

        # Reset hidden neuron biases.
        layer.bias[indices] = 0.0

        # Reset outgoing weights.
        next_layer.weight[:, indices] = 0.0

        # Reset neuron metadata.
        self.utilities[layer_index][indices] = 0.0

        self.ages[layer_index][indices] = 0

        self.total_replacements[layer_index] += (
            num_neurons
        )

    @torch.no_grad()
    def _select_and_replace(self, layer_index):
        """Select mature neurons with the lowest utility."""

        eligible = (
            self.ages[layer_index]
            > self.maturity_threshold
        )

        num_eligible = int(eligible.sum().item())

        if num_eligible == 0:
            return

        # Accumulate fractional replacements.
        self.replacement_budgets[layer_index] += (
            num_eligible * self.replacement_rate
        )

        num_to_replace = int(
            self.replacement_budgets[layer_index]
        )

        num_to_replace = min(
            num_to_replace,
            num_eligible,
        )

        if num_to_replace == 0:
            return

        # Immature neurons cannot be selected.
        masked_utilities = (
            self.utilities[layer_index].masked_fill(
                ~eligible,
                float("inf"),
            )
        )

        # Find eligible neurons with the lowest utility.
        indices = torch.topk(
            masked_utilities,
            k=num_to_replace,
            largest=False,
        ).indices

        self._replace_neurons(
            layer_index,
            indices,
        )

        self.replacement_budgets[layer_index] -= (
            num_to_replace
        )

    @torch.no_grad()
    def step(self, activations):
        """Perform a CBP update after standard SGD."""

        if len(activations) != len(self.utilities):
            raise ValueError(
                "Expected one activation tensor "
                "per hidden layer."
            )

        if self.replacement_rate == 0:
            return

        for layer_index, activation in enumerate(
            activations
        ):
            self._update_utility(
                layer_index,
                activation,
            )

            self._select_and_replace(layer_index)

    def state_dict(self):
        """Return CBP state for checkpoint saving."""

        return {
            "utilities": self.utilities,
            "ages": self.ages,
            "replacement_budgets": (
                self.replacement_budgets.copy()
            ),
            "total_replacements": (
                self.total_replacements.copy()
            ),
            "generator_state": self.generator.get_state(),
            "replacement_rate": self.replacement_rate,
            "decay_rate": self.decay_rate,
            "maturity_threshold": self.maturity_threshold,
        }

    def load_state_dict(self, state):
        """Restore CBP state from a checkpoint."""

        self.utilities = [
            value.to(self.device)
            for value in state["utilities"]
        ]

        self.ages = [
            value.to(self.device)
            for value in state["ages"]
        ]

        self.replacement_budgets = list(
            state["replacement_budgets"]
        )

        self.total_replacements = list(
            state["total_replacements"]
        )

        self.replacement_rate = state["replacement_rate"]
        self.decay_rate = state["decay_rate"]

        self.maturity_threshold = (
            state["maturity_threshold"]
        )

        self.generator.set_state(
            state["generator_state"].cpu()
        )

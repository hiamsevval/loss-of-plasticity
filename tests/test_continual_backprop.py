
import math

import torch

from src.model import MLP
from src.continual_backprop import ContinualBackprop


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(42)

    model = MLP(
        hidden_size=16,
        num_hidden_layers=3,
    ).to(device)

    cbp = ContinualBackprop(
        model=model,
        replacement_rate=0.1,
        decay_rate=0.99,
        maturity_threshold=5,
        seed=42,
    )

    print("Device:", device)

    # Test 1: Initial CBP state.
    for utility, age in zip(
        cbp.utilities,
        cbp.ages,
    ):
        assert utility.shape == (16,)
        assert age.shape == (16,)
        assert (utility == 0).all()
        assert (age == 0).all()

    print("[PASS] Initial CBP state")

    # Test 2: Neuron utility calculation.
    x = torch.rand(1, 784, device=device)

    with torch.no_grad():
        logits, activations = model(
            x,
            return_activations=True,
        )

        expected = (
            0.01
            * activations[0].abs().mean(dim=0)
            * model.hidden_layers[1].weight.abs().sum(dim=0)
        )

    cbp.step(activations)

    assert torch.allclose(
        cbp.utilities[0],
        expected,
        atol=1e-6,
    )

    print("[PASS] Contribution utility calculation")

    # Test 3: Age tracking.
    for age in cbp.ages:
        assert (age == 1).all()

    print("[PASS] Age tracking")

    # Test 4: Immature neurons are protected.
    for _ in range(4):
        cbp.step(activations)

    assert sum(cbp.total_replacements) == 0

    print("[PASS] Maturity threshold protection")

    # Test 5: Explicit neuron replacement.
    index = torch.tensor([3], device=device)

    old_weights = (
        model.hidden_layers[0].weight.detach().clone()
    )

    old_outgoing = (
        model.hidden_layers[1].weight.detach().clone()
    )

    cbp._replace_neurons(0, index)

    new_weights = model.hidden_layers[0].weight

    assert not torch.equal(
        old_weights[3],
        new_weights[3],
    )

    print("[PASS] Incoming weight reinitialization")

    # Test 6: Outgoing weights reset.
    assert (
        model.hidden_layers[1].weight[:, 3] == 0
    ).all()

    print("[PASS] Outgoing weight reset")

    # Test 7: Age, utility and bias reset.
    assert cbp.ages[0][3].item() == 0
    assert cbp.utilities[0][3].item() == 0
    assert model.hidden_layers[0].bias[3].item() == 0

    print("[PASS] Replaced neuron state reset")

    # Test 8: Unselected neurons remain unchanged.
    mask = torch.ones(
        16,
        dtype=torch.bool,
        device=device,
    )

    mask[3] = False

    assert torch.equal(
        old_weights[mask],
        new_weights[mask],
    )

    assert torch.equal(
        old_outgoing[:, mask],
        model.hidden_layers[1].weight[:, mask],
    )

    print("[PASS] Unselected neurons preserved")

    # Test 9: Initialization bounds.
    bound = math.sqrt(6.0 / 784)

    assert (
        new_weights[3].abs() <= bound
    ).all()

    print("[PASS] Kaiming initialization bounds")

    # Test 10: Automatic selection and replacement.
    cbp.ages[0].fill_(10)
    cbp.utilities[0].fill_(1.0)

    # Neuron 7 has the lowest eligible utility.
    cbp.utilities[0][7] = 0.001

    # Neuron 8 has lower utility but is immature.
    cbp.utilities[0][8] = 0.0
    cbp.ages[0][8] = 0

    cbp.replacement_budgets[0] = 0.0

    cbp._select_and_replace(0)

    assert cbp.ages[0][7].item() == 0

    assert (
        model.hidden_layers[1].weight[:, 7] == 0
    ).all()

    print("[PASS] Lowest eligible utility selection")

    # Test 11: CBP state restoration.
    state = cbp.state_dict()

    restored = ContinualBackprop(model)

    restored.load_state_dict(state)

    for original, recovered in zip(
        cbp.utilities,
        restored.utilities,
    ):
        assert torch.equal(original, recovered)

    for original, recovered in zip(
        cbp.ages,
        restored.ages,
    ):
        assert torch.equal(original, recovered)

    assert (
        cbp.total_replacements
        == restored.total_replacements
    )

    assert (
        cbp.replacement_budgets
        == restored.replacement_budgets
    )

    assert torch.equal(
        cbp.generator.get_state(),
        restored.generator.get_state(),
    )

    print("[PASS] CBP state restoration")

    print("\nAll CBP tests passed!")


if __name__ == "__main__":
    main()

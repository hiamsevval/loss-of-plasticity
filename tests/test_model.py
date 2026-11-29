
import torch
import torch.nn as nn

from src.model import MLP


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(42)

    model = MLP(
        input_size=784,
        hidden_size=256,
        num_hidden_layers=3,
        num_classes=10,
    ).to(device)

    print("Device:", device)
    print("\nModel architecture:")
    print(model)

    # Test 1: Number of hidden layers.
    assert len(model.hidden_layers) == 3

    print("\n[PASS] Number of hidden layers")

    # Test 2: Weight dimensions.
    assert model.hidden_layers[0].weight.shape == (256, 784)
    assert model.hidden_layers[1].weight.shape == (256, 256)
    assert model.hidden_layers[2].weight.shape == (256, 256)
    assert model.output_layer.weight.shape == (10, 256)

    print("[PASS] Weight dimensions")

    # Generate a sample input.
    x = torch.rand(1, 784, device=device)

    # Test 3: Forward propagation.
    logits = model(x)

    assert logits.shape == (1, 10)
    assert torch.isfinite(logits).all()

    print("[PASS] Forward propagation")

    # Test 4: Hidden activations.
    logits, activations = model(
        x,
        return_activations=True,
    )

    assert len(activations) == 3

    for activation in activations:
        assert activation.shape == (1, 256)
        assert torch.isfinite(activation).all()
        assert (activation >= 0).all()

    print("[PASS] Hidden activations")

    # Test 5: Cross-entropy loss.
    target = torch.tensor([5], device=device)

    criterion = nn.CrossEntropyLoss()

    loss = criterion(logits, target)

    assert torch.isfinite(loss)
    assert loss.item() >= 0

    print("[PASS] Cross-entropy loss")

    # Test 6: Backward propagation.
    model.zero_grad()
    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()

    print("[PASS] Backward propagation")

    # Test 7: Optimizer updates model parameters.
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.003,
    )

    old_weights = (
        model.output_layer.weight.detach().clone()
    )

    optimizer.step()

    new_weights = model.output_layer.weight.detach()

    assert not torch.equal(old_weights, new_weights)

    print("[PASS] Optimizer weight update")

    # Test 8: Number of trainable parameters.
    total_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    expected_parameters = (
        784 * 256 + 256
        + 256 * 256 + 256
        + 256 * 256 + 256
        + 256 * 10 + 10
    )

    assert total_parameters == expected_parameters

    print("[PASS] Parameter count")

    print("\nTotal parameters:", total_parameters)
    print("All model tests passed!")


if __name__ == "__main__":
    main()

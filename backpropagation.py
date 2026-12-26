import torch

weight = torch.tensor(1.0, requires_grad=True)

x = torch.tensor(2.0)

target = torch.tensor(10.0)

optimizer = torch.optim.SGD([weight], lr=0.1)

for epoch in range(10):

    optimizer.zero_grad()

    prediction = x * weight

    loss = (prediction - target) ** 2

    loss.backward()

    print(f"Epoch: {epoch + 1}")
    print(f"Weight: {weight.item():.6f}")
    print(f"Prediction: {prediction.item():.6f}")
    print(f"Loss: {loss.item():.6f}")
    print(f"Gradient: {weight.grad.item():.6f}")

    optimizer.step()

    print("-----------------------")
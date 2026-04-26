import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# 1. Dataset: 100 examples, 4 inputs each
X = torch.rand(100, 4)

# 2. Correct answers using a fake rule
y = X[:, 0] * 2 + X[:, 1] * 3 - X[:, 2] + X[:, 3] * 0.5
y = y.view(100, 1)


# 3. Model: 4 inputs -> 10 hidden neurons -> 1 output
class SimpleNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        self.hidden = nn.Linear(4, 10)
        self.relu = nn.ReLU()
        self.output = nn.Linear(10, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        return x


model = SimpleNeuralNetwork()

# 4. Loss function
loss_function = nn.MSELoss()

# 5. Optimizer
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 6. Store loss values for plotting
loss_values = []

# 7. Train for 100 epochs
for epoch in range(100):
    predictions = model(X)

    loss = loss_function(predictions, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_values.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

# 8. Plot training loss
plt.plot(loss_values)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.show()
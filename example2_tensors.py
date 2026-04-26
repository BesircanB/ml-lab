import torch
import torch.nn as nn
import torch.optim as optim

# 1. Synthetic dataset
# X has 100 samples, each sample has 4 input values
X = torch.rand(100, 4)

# y is the target output
# Simple fake rule: output depends on the 4 inputs
y = X[:, 0] * 2 + X[:, 1] * 3 - X[:, 2] + X[:, 3] * 0.5
y = y.view(100, 1)


# 2. Define neural network
class SimpleNeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        # input layer: 4 inputs → hidden layer: 10 neurons
        self.hidden = nn.Linear(4, 10)

        # ReLU activation
        self.relu = nn.ReLU()

        # hidden layer: 10 neurons → output layer: 1 neuron
        self.output = nn.Linear(10, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        return x


# 3. Create model
model = SimpleNeuralNetwork()

# 4. Loss function and optimizer
loss_function = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)


# 5. Train model
for epoch in range(100):
    prediction = model(X)

    loss = loss_function(prediction, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")


# 6. Test one prediction
test_input = torch.tensor([[0.5, 0.2, 0.1, 0.7]])
test_prediction = model(test_input)

print("\nTest input:", test_input)
print("Prediction:", test_prediction.item())
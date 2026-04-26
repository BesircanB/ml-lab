import torch

# 1. Create a 5x5 tensor
x = torch.rand(5, 5)


# 2. Compute operations

# Transpose(rows become columns and columns become rows)

x_transpose = x.T

# Element-wise multiplication (x * x)
x_elementwise = x * x

# Matrix multiplication (x @ x rowsxcolumns)
x_matrix = torch.matmul(x, x)

# 3. Display results

print("Original Tensor:\n", x)

print("Shape of x:", x.shape)

print("\nTranspose:\n", x_transpose)

print("\nElement-wise Multiplication:\n", x_elementwise)

print("\nMatrix Multiplication:\n", x_matrix)
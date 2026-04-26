🧠 Machine Learning Lab with PyTorch


🚀 Overview
This repository contains a complete hands-on exploration of machine learning fundamentals using PyTorch, starting from tensors and ending with CNN-based image classification and architecture experiments.

📊 Learning Journey
Tensors → Neural Networks → Training → CNN → Visualization → Mini Projects

📂 Project Structure
ML-LAB/
│
├── example1_tensors.py          # Tensor operations
├── example2_model.py            # Neural network basics
├── example3_training.py         # Training loop & loss
├── example4_cnn.py              # CNN for MNIST
├── example5_filters.py          # CNN filter visualization
│
├── project_regression.py        # Regression model
├── project_image_classification.py
├── project_architecture_experiment.py
│
├── requirements.txt
└── README.md

🧪 Exercises
🔹 Tensor Operations
Created and manipulated tensors
Matrix multiplication & transpose
Foundation of neural networks

🔹 Neural Network Fundamentals
Built models using nn.Linear
Understood weights, bias, and neurons
Implemented forward propagation

🔹 Training Process
Implemented:
Loss (MSELoss)
Optimizer (Adam)
Built full training loop
Visualized learning with loss graphs

🔹 Convolutional Neural Networks (CNN)
Built CNN for handwritten digit classification
Used:
Convolution layers
Pooling layers
Fully connected layers

🔹 Filter Visualization
Extracted learned convolution filters
Visualized them using Matplotlib

🔹 Spiking Neural Networks (Conceptual)
Compared classical NN vs SNN
Understood biologically-inspired computation

🧩 Mini Projects
📈 Regression Model
Learned numerical relationships
Built fully connected neural network

🖼️ Image Classification
MNIST dataset
CNN-based digit recognition

🧪 Architecture Experimentation
Compared:
Simple CNN
Deeper CNN
Observed impact of network depth on accuracy

🖼️ Sample Output (Filters Visualization)
Example: 3×3 convolution filter learned by CNN
You can generate visual outputs by running:
python example5_filters.py

⚙️ Tech Stack
Python
PyTorch
Torchvision
NumPy
Matplotlib

▶️ How to Run
1. Install dependencies
pip install -r requirements.txt
2. Run any experiment
python example4_cnn.py

🧠 Key Concepts Learned
Neural networks = matrix operations
nn.Linear = neurons (weights + bias)
Training = forward → loss → backward → update
CNN = feature extraction from images
Architecture design affects performance

📌 Summary
This project demonstrates a full pipeline:
From raw data → model design → training → evaluation → visualization

⭐ Notes
This repository was created as part of a machine learning lab to understand deep learning concepts step by step using PyTorch.


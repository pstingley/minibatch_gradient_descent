# minibatch_gradient_decent.py
# This is a simple gradient descent regressor.  It is not a neural network.
# Neural networks (RNNs or CNNs) can use minibatch to make them less resource 
# intensive, but PyTorch or Tensorflow would be better tools for this.
# Use minibatch KMeans when scalability, memory efficiency, and real-time 
# processing are crucial, especially with large datasets or limited resources
# also with streaming data. 
# There is some lack of accuracy.  If accuracy is primary, choose KMeans


import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

# Generate synthetic data
np.random.seed(0)
X = 2 * np.random.rand(100, 1)
y = (4 + 3 * X + np.random.randn(100, 1)).ravel()  # Linear relationship with noise, flattened to 1D

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Initialize the SGDRegressor
sgd_reg = SGDRegressor(
    max_iter=1,  # We will control epochs manually
    tol=None,    # Disable early stopping
    learning_rate="constant",
    eta0=0.01,
    random_state=0
)

# Hyperparameters
epochs = 100
batch_size = 20  # Manually specify batch size

# Minibatch Gradient Descent using SGDRegressor with partial_fit
loss_history = []
for epoch in range(epochs):
    # Shuffle the data at the beginning of each epoch
    shuffled_indices = np.random.permutation(len(X_scaled))
    X_shuffled = X_scaled[shuffled_indices]
    y_shuffled = y[shuffled_indices]
    
    # Process each mini-batch
    for i in range(0, len(X_scaled), batch_size):
        X_batch = X_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]
        
        # Perform a partial fit on the current minibatch
        sgd_reg.partial_fit(X_batch, y_batch)
    
    # Calculate and record loss for the entire dataset
    y_pred = sgd_reg.predict(X_scaled)
    loss = mean_squared_error(y, y_pred)
    loss_history.append(loss)
    
    # Print loss every 10 epochs
    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Loss = {loss:.4f}")

# Plot loss over epochs
plt.plot(range(epochs), loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss (Mean Squared Error)")
plt.title("Loss over Epochs (Minibatch Gradient Descent with SGDRegressor)")
plt.show()

# Final parameters
print(f"Trained weight: {sgd_reg.coef_[0]:.4f}, Trained bias: {sgd_reg.intercept_[0]:.4f}")

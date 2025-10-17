import itertools
import numpy as np
import os
import sys
import pickle
import preprocessor
import time

np.random.seed(1)

# Hyperparameter search space
lr_values = [0.0008]
epoch_values = [10]
batch_values = [64]
beta1_vals = [0.9]
beta2_vals = [0.99]

# Neural network architecture (fixed)
layer_dims = [625, 512, 256, 128, 32, 8]

def sigmoid_activation(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_gradient(x):
    s = sigmoid_activation(x)
    return s * (1 - s)

def initialize_parameters_with_distribution(dims):
    weight_dist = {
        'fc1': {'mean': -0.0004, 'std': 0.1316},
        'fc2': {'mean': 0.0005, 'std': 0.1200},
        'fc3': {'mean': 0.0009, 'std': 0.1459},
        'fc4': {'mean': -0.0066, 'std': 0.2933},
        'fc5': {'mean': 0.0103, 'std': 1.1741}
    }
    
    bias_dist = {
        'fc1': {'mean': 0.0, 'std': 0.0},
        'fc2': {'mean': 0.0, 'std': 0.0},
        'fc3': {'mean': 0.0, 'std': 0.0},
        'fc4': {'mean': 0.0, 'std': 0.0},
        'fc5': {'mean': 0.0, 'std': 0.9381}
    }

    params = {}
    for l in range(1, len(dims)):
        layer = f"fc{l}"
        params[f"W{l}"] = np.random.normal(weight_dist[layer]['mean'], weight_dist[layer]['std'], (dims[l-1], dims[l]))
        params[f"b{l}"] = np.random.normal(bias_dist[layer]['mean'], bias_dist[layer]['std'], (1, dims[l]))

    return params

def initialize_optimizer(parameters):
    velocity = {}
    scale = {}
    for l in range(1, len(parameters) // 2 + 1):
        velocity[f"dW{l}"] = np.zeros_like(parameters[f"W{l}"])
        velocity[f"db{l}"] = np.zeros_like(parameters[f"b{l}"])
        scale[f"dW{l}"] = np.zeros_like(parameters[f"W{l}"])
        scale[f"db{l}"] = np.zeros_like(parameters[f"b{l}"])
    return velocity, scale

def softmax_output(z):
    exp_values = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_values / np.sum(exp_values, axis=1, keepdims=True)

def forw_pass(X, parameters):
    cache = {}
    A = X
    for l in range(1, len(parameters) // 2 + 1):
        Z = np.dot(A, parameters[f"W{l}"]) + parameters[f"b{l}"]
        if l == len(parameters) // 2:
            A = softmax_output(Z)
        else:
            A = sigmoid_activation(Z)
        cache[f"A{l}"] = A
        cache[f"Z{l}"] = Z
    return A, cache

def calculate_loss(predictions, labels):
    m = labels.shape[0]
    return -np.sum(labels * np.log(predictions)) / m

def back_pass(X, Y, parameters, cache):
    grads = {}
    m = X.shape[0]
    L = len(parameters) // 2
    dAL = cache[f"A{L}"] - Y
    
    for l in reversed(range(1, L + 1)):
        dZ = dAL if l == L else np.dot(dZ, parameters[f"W{l+1}"].T) * sigmoid_gradient(cache[f"Z{l}"])
        A_prev = X if l == 1 else cache[f"A{l-1}"]
        grads[f"dW{l}"] = np.dot(A_prev.T, dZ) / m
        grads[f"db{l}"] = np.sum(dZ, axis=0, keepdims=True) / m
    
    return grads

def adam_optimizer_update(parameters, grads, v, s, t, lr, beta1, beta2, epsilon):
    L = len(parameters) // 2
    v_corrected = {}
    s_corrected = {}

    for l in range(1, L + 1):
        # Update first moment estimates
        v[f"dW{l}"] = beta1 * v[f"dW{l}"] + (1 - beta1) * grads[f"dW{l}"]
        v[f"db{l}"] = beta1 * v[f"db{l}"] + (1 - beta1) * grads[f"db{l}"]

        # Update second moment estimates
        s[f"dW{l}"] = beta2 * s[f"dW{l}"] + (1 - beta2) * np.square(grads[f"dW{l}"])
        s[f"db{l}"] = beta2 * s[f"db{l}"] + (1 - beta2) * np.square(grads[f"db{l}"])

        # Compute bias-corrected estimates
        v_corrected[f"dW{l}"] = v[f"dW{l}"] / (1 - beta1**t)
        v_corrected[f"db{l}"] = v[f"db{l}"] / (1 - beta1**t)
        s_corrected[f"dW{l}"] = s[f"dW{l}"] / (1 - beta2**t)
        s_corrected[f"db{l}"] = s[f"db{l}"] / (1 - beta2**t)

        # Update parameters
        parameters[f"W{l}"] -= lr * v_corrected[f"dW{l}"] / (np.sqrt(s_corrected[f"dW{l}"]) + epsilon)
        parameters[f"b{l}"] -= lr * v_corrected[f"db{l}"] / (np.sqrt(s_corrected[f"db{l}"]) + epsilon)

    return parameters, v, s

def train_network(minibatches, layer_dims, n_classes, lr, n_epochs, beta1, beta2, epsilon):
    parameters = initialize_parameters_with_distribution(layer_dims)
    v, s = initialize_optimizer(parameters)
    t = 0
    losses_per_epoch = []
    start_time = time.time()
    for epoch in range(n_epochs):
        epoch_loss = []
        # start_time = time.time()

        for X, Y in minibatches:
            t += 1
            Y_encoded = np.eye(n_classes)[Y]
            preds, cache = forw_pass(X, parameters)
            loss = calculate_loss(preds, Y_encoded)
            epoch_loss.append(loss)

            gradients = back_pass(X, Y_encoded, parameters, cache)
            parameters, v, s = adam_optimizer_update(parameters, gradients, v, s, t, lr, beta1, beta2, epsilon)
        
        avg_loss = np.mean(epoch_loss)
        losses_per_epoch.append(avg_loss)
        # print(f"Epoch {epoch}, Avg Loss: {avg_loss:.4f}, Time: {time.time() - start_time:.2f}s")

        if time.time() - start_time > 700:
            break

    return parameters, losses_per_epoch

def format_parameters_for_saving(parameters):
    formatted = {"weights": {}, "bias": {}}
    L = len(parameters) // 2

    for l in range(1, L + 1):
        formatted["weights"][f'fc{l}'] = parameters[f'W{l}']
        formatted["bias"][f'fc{l}'] = parameters[f'b{l}'].flatten()

    return formatted

def load_data_batches(data_directory, batch_size):
    """Load data batches for training and validation."""
    mode = "train"
    csv_file = os.path.join(data_directory, f"{mode}.csv")
    dataset = preprocessor.CustomImageDataset(root_dir=data_directory, csv=csv_file, transform=preprocessor.numpy_transform)
    dataloader = preprocessor.DataLoader(dataset, batch_size=batch_size)
    return dataloader

def run_classification(data_dir, lr, n_epochs, batch_size, beta1, beta2):
    epsilon = 1e-8
    n_classes = 8
    minibatches = load_data_batches(data_dir, batch_size)
    parameters, losses = train_network(minibatches, layer_dims, n_classes, lr, n_epochs, beta1, beta2, epsilon)
    formatted_params = format_parameters_for_saving(parameters)
    return formatted_params, losses

def hyperparameter_search(data_path):
    return ( 0.0008, 100,  16,  0.9,  0.99)
    # """Search for the best hyperparameters based on the loss."""
    # best_loss = float('inf')
    # best_params = None
    # all_losses = {}
    # param_combinations = []

    # for lr, epochs, batch_size, beta1, beta2 in itertools.product(
    #         lr_values, epoch_values, batch_values, beta1_vals, beta2_vals):
        
    #     print(f"Testing with lr: {lr}, epochs: {epochs}, batch: {batch_size}, beta1: {beta1}, beta2: {beta2}")
    #     _, losses = run_classification(data_path, lr, epochs, batch_size, beta1, beta2)
    #     params = (lr, epochs, batch_size, beta1, beta2)
    #     all_losses[params] = losses
    #     param_combinations.append(params)
    #     final_loss = losses[-1]
    #     print(f"Final Loss: {final_loss}")

    #     if final_loss < best_loss:
    #         best_loss = final_loss
    #         best_params = params

    # print(f"Best Params: {best_params}, with loss: {best_loss}")
    # return best_params

def custom_arg_parser(args):
    parsed_args = {}
    key = None

    for arg in args:
        if arg.startswith("--"):
            if key:
                parsed_args[key] = None
            key = arg.lstrip("--").replace("=", "").strip()
        elif "=" in arg:
            key, value = arg.split("=", 1)
            parsed_args[key.strip()] = value.strip()
        else:
            if key:
                parsed_args[key] = arg.strip()
                key = None

    if key and key not in parsed_args:
        parsed_args[key] = None

    return parsed_args

def main():
    arguments = custom_arg_parser(sys.argv[1:])
    dataset_path = arguments.get('dataset_root')
    weights_path = arguments.get('save_weights_path')
    best_hyperparams = hyperparameter_search(dataset_path)
    # print(f"Optimal Hyperparameters: {best_hyperparams}")
    final_weights, _ = run_classification(dataset_path, *best_hyperparams)
    with open(weights_path, 'wb') as file:
        pickle.dump(final_weights, file)
if __name__ == "__main__":
    main()

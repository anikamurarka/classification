import sys
import pandas as pd
import os
import preprocessor 
import numpy as np
from copy import deepcopy
import pickle
import time


# Global variables for Adam optimizer
global vel, vel_sq
vel = {}
vel_sq = {}

global batch_norm_flags
batch_norm_flags = {1: True, 2: True, 3: False, 4: False}

np.random.seed(0)

# apply_RELU_activation activation function
def apply_RELU_activation(z, a=0.01):
    # return 1 / (1 + np.exp(-z))
    # leaky_relu = np.where(z > 0, z, a*z)
    relu = np.where(z > 0, z, 0)
    return relu

# Derivative of the apply_RELU_activation function
def apply_RELU_derivative(z, a=0.01):
    # s = apply_RELU_activation(z)
    # return s * (1 - s)
    # return np.where(z > 0, 1, a)
    return np.where(z > 0, 1, 0)

# Batch Normalization
def batch_norm_forward(Z, gamma, beta, epsilon=1e-8):
    var = np.var(Z, axis=0, keepdims=True)
    mean = np.mean(Z, axis=0, keepdims=True)
    Z_deno = np.sqrt(var + epsilon)
    Z_norm = (Z - mean) / Z_deno
    gamma_znorm = gamma * Z_norm
    out = gamma_znorm + beta
    cache = (Z, Z_norm, mean, var, gamma, beta, epsilon)
    return_op = out, cache 
    return return_op

def batch_norm_backward(dout, cache):
    Z, Z_norm, mean, var, gamma, beta, epsilon = cache
    dimensions = Z.shape[0]
    
    dZ_norm = dout * gamma
    var_epsilon = (var + epsilon)**(-1.5)
    dvar = np.sum(dZ_norm * (Z - mean) * -0.5 * var_epsilon, axis=0)
    var_epsilon2 = np.sqrt(var + epsilon)
    dmean = np.sum(dZ_norm * -1 / var_epsilon2, axis=0)
    zmean = np.mean(-2 * (Z - mean), axis=0)
    dmean = dmean + dvar * zmean
    
    deriv_Z = dZ_norm / var_epsilon2 \
        + dvar * 2 * (Z - mean) \
        / dimensions + dmean / dimensions
    doutznorm = dout * Z_norm
    deriv_gamma = np.sum(doutznorm, axis=0)
    deriv_beta = np.sum(dout, axis=0)
    
    return deriv_Z, deriv_gamma, deriv_beta


# Initialize parameters for an n-layer neural network
def initialize_NN_parameters(layer_dims):
    parameters = {}

    for l in range(1, len(layer_dims)):
        parameters[f"W{l}"] = np.random.randn(layer_dims[l-1], layer_dims[l]) * np.sqrt(1 / (layer_dims[l-1] + layer_dims[l])).astype(np.float64)
        parameters[f"b{l}"] = np.zeros((1, layer_dims[l]))
        parameters[f"gamma{l}"] = np.ones((1, layer_dims[l]))
        parameters[f"beta{l}"] = np.zeros((1, layer_dims[l]))

    return parameters


def softmax(z):
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# Forward propagation
def forward_propagation(X, parameters):
    caches = {}
    A = X
    L = len(parameters) // 4  # Number of layers in the network

    for l in range(1, L + 1):
        Z = np.dot(A, parameters[f"W{l}"]) + parameters[f"b{l}"]
        if l != L:
            if batch_norm_flags.get(l, False):  # Check if batch norm is enabled for layer l
                Z, bn_cache = batch_norm_forward(Z, parameters[f"gamma{l}"], parameters[f"beta{l}"])
                caches[f"bn_cache{l}"] = bn_cache
            A = apply_RELU_activation(Z)
        else:
            A = softmax(Z)
        
        caches[f"A{l}"] = A
        caches[f"Z{l}"] = Z

    return A, caches

# Compute the cross-entropy loss
def compute_loss(AL, Y):
    m = Y.shape[0]
    loss = -1/m * np.sum(Y * np.log(AL))
    return loss

def softmax_derivative(A, Y):
    return A - Y

# Backward propagation
def backward_propagation(X, Y, parameters, caches):
    grads = {}
    dimension = X.shape[0]
    last_layer_L = len(parameters) // 4  # Number of layers in the network
    AL = caches[f"A{last_layer_L}"]

    dAL = AL - Y

    for l in reversed(range(1, last_layer_L + 1)):
        if l == last_layer_L:
            dZ = softmax_derivative(AL, Y)
        else:
            relu_op = apply_RELU_derivative(caches[f'Z{l}'])
            dZ = np.dot(dZ, parameters[f'W{l+1}'].T) * relu_op
            condition = batch_norm_flags.get(l, False)
            if condition:
                bnback = batch_norm_backward(dZ, caches[f"bn_cache{l}"])
                dZ, dgamma, dbeta = bnback
                grads[f"dgamma{l}"], grads[f"dbeta{l}"] = dgamma, dbeta
            
        A_prev = X if l == 1 else caches[f"A{l-1}"]
        grads[f"db{l}"] = np.sum(dZ, axis=0, keepdims=True) / dimension
        grads[f"dW{l}"] = np.dot(A_prev.T, dZ) / dimension

    return grads

# Update parameters using Adam optimizer
def update_parameters_adam_v1(parameters, grads, learning_rate, t, beta1=0.9, beta2=0.999, epsilon=1e-8):
    last_layer_L = len(parameters) // 4  # Number of layers in the network
    global vel, vel_sq
    
    # Initialize momentum and RMSProp terms
    if 'm' not in vel:
        vel['m'], vel['v'], vel_sq['m'], vel_sq['v'] = {}, {}, {}, {}

    for l in range(1, last_layer_L + 1):
        # Momentum terms (first moment estimate)
        vel['m'][f"dW{l}"] = beta1 * vel.get(f"dW{l}", 0) \
            + (1 - beta1) * grads[f"dW{l}"]
        vel['m'][f"db{l}"] = beta1 * vel.get(f"db{l}", 0) \
            + (1 - beta1) * grads[f"db{l}"]
        if l != last_layer_L:
            vel['m'][f"dgamma{l}"] = beta1 * vel.get(f"dgamma{l}", 0) \
                + (1 - beta1) * grads[f"dgamma{l}"]
            vel['m'][f"dbeta{l}"] = beta1 * vel.get(f"dbeta{l}", 0) \
                + (1 - beta1) * grads[f"dbeta{l}"]

        # RMSProp terms (second moment estimate)
        vel_seq_get_W = vel_sq.get(f"dW{l}", 0)
        vel_sq['v'][f"dW{l}"] = beta2 *  vel_seq_get_W \
            + (1 - beta2) * (grads[f"dW{l}"] ** 2)
        vel_seq_get_B = vel_sq.get(f"db{l}", 0) 
        vel_sq['v'][f"db{l}"] = beta2 * vel_seq_get_B \
            + (1 - beta2) * (grads[f"db{l}"] ** 2)
        if l != last_layer_L:
            vel_seq_get_gamma = vel_sq.get(f"dgamma{l}", 0)
            vel_sq['v'][f"dgamma{l}"] = beta2 * vel_seq_get_gamma \
                  + (1 - beta2) * (grads[f"dgamma{l}"] ** 2)
            vel_seq_get = vel_sq.get(f"dbeta{l}", 0)
            vel_sq['v'][f"dbeta{l}"] = beta2 * vel_seq_get \
                + (1 - beta2) * (grads[f"dbeta{l}"] ** 2)

        # Bias correction for momentum and RMSProp
        b1t = (1 - beta1 ** t)
        m_hat_dW = vel['m'][f"dW{l}"] / b1t
        m_hat_db = vel['m'][f"db{l}"] / b1t
        b2t = (1 - beta2 ** t)
        v_hat_dW = vel_sq['v'][f"dW{l}"] / b2t
        v_hat_db = vel_sq['v'][f"db{l}"] / b2t

        # Update parameters
        w_deno =  (np.sqrt(v_hat_dW) + epsilon)
        parameters[f"W{l}"] -= learning_rate * m_hat_dW / w_deno
        b_deno = (np.sqrt(v_hat_db) + epsilon)
        parameters[f"b{l}"] -= learning_rate * m_hat_db / b_deno
        if l != last_layer_L:
            b1t = (1 - beta1 ** t)
            m_hat_dgamma = vel['m'][f"dgamma{l}"] / b1t
            m_hat_dbeta = vel['m'][f"dbeta{l}"] / b1t
            b2t = (1 - beta2 ** t)
            v_hat_dgamma = vel_sq['v'][f"dgamma{l}"] / b2t
            v_hat_dbeta = vel_sq['v'][f"dbeta{l}"] / b2t
            gamma_deno = (np.sqrt(v_hat_dgamma) + epsilon)
            parameters[f"gamma{l}"] -= learning_rate * m_hat_dgamma / gamma_deno
            beta_deno = (np.sqrt(v_hat_dbeta) + epsilon)
            parameters[f"beta{l}"] -= learning_rate * m_hat_dbeta / beta_deno

    return parameters

# Update parameters using Adam optimizer
def update_parameters_adam(parameters, grads, learning_rate, t, beta1=0.9, beta2=0.999, epsilon=1e-8):
    last_layer_L = len(parameters) // 4  # Number of layers in the network
    global vel, vel_sq

    # Initialize momentum and RMSProp terms
    for l in range(1, last_layer_L + 1):
        # Initialize the first moment (momentum) and second moment (RMSProp) terms if they don't exist
        if f"dW{l}" not in vel:
            vel[f"dW{l}"] = np.zeros_like(grads[f"dW{l}"])
            vel[f"db{l}"] = np.zeros_like(grads[f"db{l}"])
            vel_sq[f"dW{l}"] = np.zeros_like(grads[f"dW{l}"])
            vel_sq[f"db{l}"] = np.zeros_like(grads[f"db{l}"])

            if l != last_layer_L and batch_norm_flags.get(l, False):
                vel[f"dgamma{l}"] = np.zeros_like(grads[f"dgamma{l}"])
                vel[f"dbeta{l}"] = np.zeros_like(grads[f"dbeta{l}"])
                vel_sq[f"dgamma{l}"] = np.zeros_like(grads[f"dgamma{l}"])
                vel_sq[f"dbeta{l}"] = np.zeros_like(grads[f"dbeta{l}"])

        # Momentum terms (first moment estimate)
        vel[f"dW{l}"] = beta1 * vel[f"dW{l}"] + (1 - beta1) * grads[f"dW{l}"]
        vel[f"db{l}"] = beta1 * vel[f"db{l}"] + (1 - beta1) * grads[f"db{l}"]

        if l != last_layer_L and batch_norm_flags.get(l, False):
            vel[f"dgamma{l}"] = beta1 * vel[f"dgamma{l}"] + (1 - beta1) * grads[f"dgamma{l}"]
            vel[f"dbeta{l}"] = beta1 * vel[f"dbeta{l}"] + (1 - beta1) * grads[f"dbeta{l}"]

        # RMSProp terms (second moment estimate)
        vel_sq[f"dW{l}"] = beta2 * vel_sq[f"dW{l}"] + (1 - beta2) * (grads[f"dW{l}"] ** 2)
        vel_sq[f"db{l}"] = beta2 * vel_sq[f"db{l}"] + (1 - beta2) * (grads[f"db{l}"] ** 2)

        if l != last_layer_L and batch_norm_flags.get(l, False):
            vel_sq[f"dgamma{l}"] = beta2 * vel_sq[f"dgamma{l}"] + (1 - beta2) * (grads[f"dgamma{l}"] ** 2)
            vel_sq[f"dbeta{l}"] = beta2 * vel_sq[f"dbeta{l}"] + (1 - beta2) * (grads[f"dbeta{l}"] ** 2)

        # Bias correction for momentum and RMSProp
        m_hat_dW = vel[f"dW{l}"] \
            / (1 - beta1 ** t)
        m_hat_db = vel[f"db{l}"] \
            / (1 - beta1 ** t)
        v_hat_dW = vel_sq[f"dW{l}"] \
            / (1 - beta2 ** t)
        v_hat_db = vel_sq[f"db{l}"] \
            / (1 - beta2 ** t)

        # Update parameters
        parameters[f"W{l}"] -= learning_rate * m_hat_dW \
            / (np.sqrt(v_hat_dW) + epsilon)
        parameters[f"b{l}"] -= learning_rate * m_hat_db \
            / (np.sqrt(v_hat_db) + epsilon)

        if l != last_layer_L and batch_norm_flags.get(l, False):
            m_hat_dgamma = vel[f"dgamma{l}"] \
                / (1 - beta1 ** t)
            m_hat_dbeta = vel[f"dbeta{l}"] \
                / (1 - beta1 ** t)
            v_hat_dgamma = vel_sq[f"dgamma{l}"] \
                / (1 - beta2 ** t)
            v_hat_dbeta = vel_sq[f"dbeta{l}"] \
                / (1 - beta2 ** t)

            parameters[f"gamma{l}"] -= learning_rate * m_hat_dgamma \
                / (np.sqrt(v_hat_dgamma) + epsilon)
            parameters[f"beta{l}"] -= learning_rate * m_hat_dbeta \
                / (np.sqrt(v_hat_dbeta) + epsilon)

    return parameters


# Modify training function to use Adam optimizer
def train_neural_network_adam(minibatches, layer_dims, num_classes, learning_rate, num_epochs, eta_0, k, val_data):
    parameters = initialize_NN_parameters(layer_dims)
    # print(parameters)

    minibatches_ = []
    for X, Y in minibatches:
        minibatches_.append([X, Y])
    val_acc_prev = 0

    t0 = time.time()
    t = 1  # Initialize the time step for Adam
    for epoch in range(num_epochs):
        cost = []
        for X, Y in minibatches_:
            Y = np.eye(num_classes)[Y]
            AL, caches = forward_propagation(X, parameters)
            loss = compute_loss(AL, Y)
            cost.append(loss)
            grads = backward_propagation(X, Y, parameters, caches)
            parameters = update_parameters_adam(parameters, grads, learning_rate, t)
            t += 1  # Increment time step
        # print(f"Epoch {epoch}, Loss: {np.average(cost)} \t | time: {time.time()-t0:.2f}sec")
        validation_accuracy, pred = validate_neural_network(val_data, parameters, num_classes)

        if val_acc_prev < validation_accuracy:
            val_acc_prev = validation_accuracy
            param_best = parameters
            best_pred = pred
        
        if time.time()-t0 > 700:
            break
        
    return param_best, best_pred

def format_parameters(parameters):
    formatted_params = {
        "weights": {}, 
        "bias": {}
        }
    for l in range(1, len(parameters) // 4 + 1):
        formatted_params["weights"][f'fc{l}'] = parameters[f'W{str(l)}']
        formatted_params["bias"][f'fc{l}'] = parameters[f'b{str(l)}'].reshape(-1)
    return formatted_params

# Remaining functions: date_loading, multi_classification, custom_arg_parser, and __main__ remain unchanged


def validate_neural_network(validation_minibatches, parameters, num_classes, train_minibatches=None):
    # print("computing validation score")
    all_preds = []
    all_labels = []
    
    if train_minibatches is None:
        # print("train_minibatches is None")
        X_train = None
    else:
        for X_train, _ in train_minibatches:
            pass

    for X_val, Y_val in validation_minibatches:
        # One-hot encode the labels
        Y_val_one_hot = np.eye(num_classes)[Y_val]
        
        # Forward propagation on validation set
        AL_val, _ = forward_propagation(X_val, parameters)
        
        # Store predictions and actual labels
        all_preds.append(np.argmax(AL_val, axis=1))
        all_labels.append(Y_val)
    
    # Combine all batches' predictions and labels
    all_preds = np.hstack(all_preds)
    all_labels = np.hstack(all_labels)
    # print("all_labels.shape:", all_preds.shape, all_labels.shape)
    
    # Calculate validation accuracy
    validation_accuracy = np.mean(all_preds == all_labels) * 100
    # print(f"Validation Accuracy: {validation_accuracy:.4f}%")
    return validation_accuracy, all_preds


def date_loading(root_dir, batch_size, mode="train"):
    
    #Set mode to 'train' for loading the train set for training. Set mode to 'val' for testing your model after training. 
    if mode == 'train': # Set mode to train when using the dataloader for training the model.
        csv = os.path.join(root_dir, "train.csv")

    elif mode == 'val':
        csv = os.path.join(root_dir, "val.csv")

    # Create the custom dataset
    dataset = preprocessor.CustomImageDataset(root_dir=root_dir, csv = csv, transform=preprocessor.numpy_transform)

    # Create the DataLoader
    dataloader = preprocessor.DataLoader(dataset, batch_size=batch_size)
    return dataloader



def multi_classification(train_data_path, val_data_path, pred_path):
    # fixed
    layers = [625,512,256,32,8]
    num_classes = 8

    # variable
    learning_rate = 0.01
    no_of_epochs = 200
    batch_size = 128

    
    minibatches =  date_loading(train_data_path, batch_size)
    val_data =  date_loading(val_data_path, batch_size, mode="val")
    parameters, pred = train_neural_network_adam(minibatches, layers, num_classes, learning_rate, no_of_epochs, None, None, val_data)
    formatted_params = format_parameters(parameters)

    # saving predictions
    with open(pred_path, 'wb') as file:
        pickle.dump(pred, file)
    
    return formatted_params

def parse_manual_args(arguments):
    result = {}
    key_value_pair = None

    def add_key_value(k, v=None):
        if k:
            result[k] = v

    for item in arguments:
        if item.startswith("--"):
            add_key_value(key_value_pair)
            key_value_pair = item.lstrip("--").split("=", 1)[0].strip()
            if "=" in item:
                result[key_value_pair], key_value_pair = item.split("=", 1)[1].strip(), None
        elif "=" in item:
            key_value, value = item.split("=", 1)
            add_key_value(key_value.strip(), value.strip())
            key_value_pair = None
        else:
            add_key_value(key_value_pair, item.strip())
            key_value_pair = None

    add_key_value(key_value_pair)
    return result

def __main__():
    start = time.time()
    arguments = parse_manual_args(sys.argv[1:])
    dataset_root, val_path, weights_txt_path, pred_path = arguments.get('dataset_root'), arguments.get('test_dataset_root'), arguments.get('save_weights_path'), arguments.get('save_predictions_path')
    # data = date_loading(dataset_root)
    weights = multi_classification(dataset_root, val_path, pred_path)
    with open(weights_txt_path, 'wb') as file:
        pickle.dump(weights, file)
    end = time.time()
    # print("total time taken:", end-start)

if __name__ == "__main__":
    __main__()

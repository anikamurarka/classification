import os
import sys
import pickle
import numpy as np
import preprocessor
import time  # For measuring the time taken for each epoch

# initializing manual seed for same weights initialization
np.random.seed(0)


def intialize_NN_params_xavier(layer_dimensions):
    nn_params = {}
    for l in range(1, len(layer_dimensions)):
        xavier_denominator = np.sqrt(2/layer_dimensions[l-1]).astype(np.float64)
        nn_params[f"W{l}"] = np.random.randn(layer_dimensions[l-1], 
                                              layer_dimensions[l])*xavier_denominator
        nn_params[f"b{l}"] = np.zeros((1, layer_dimensions[l]))
    return nn_params


def sigmoid_activ(z):
    sig = 1 / (1 + np.exp(-z))
    return sig

def sigmoid_derivative(z):
    sig = sigmoid_activ(z)
    sig_dervi = sig * (1 - sig)
    return sig_dervi

def forward_propaga(X, nn_parameters):
    caches = {}
    A = X
    for l in range(1, len(nn_parameters) // 2  + 1):
        WZ_1 = np.dot(A, nn_parameters[f"W{l}"])
        b =  nn_parameters[f"b{l}"]
        Z = WZ_1 + b
        caches[f"Z{l}"] = Z
        A = sigmoid_activ(Z)
        caches[f"A{l}"] = A

    return A, caches


def compute_cross_entropy_loss(AL, Y):
    m = Y.shape[0]
    loss = -1/m * np.sum(Y * np.log(AL) + (1 - Y) * np.log(1 - AL))
    return loss


def backward_propaga(X, Y, nn_params, caches):
    layer_grads = {}
    m = X.shape[0]
    final_layer_L = len(nn_params) // 2 
    AL = caches[f"A{final_layer_L}"]
    diff_AL = AL - Y

    for l in reversed(range(1, final_layer_L + 1)):
        if l != final_layer_L:
            sig_deriv = sigmoid_derivative(caches[f'Z{str(l)}'])
            dZ = np.dot(dZ,nn_params[f'W{str(l+1)}'].T) * sig_deriv
        else :
            dZ = diff_AL
        A_prev = X if l == 1 else caches[f"A{l-1}"]
        layer_grads[f"dW{l}"] = np.dot(A_prev.T, dZ) / m
        layer_grads[f"db{l}"] = np.sum(dZ, axis=0, keepdims=True) / m
        if l > 1:
            W = nn_params[f"W{l}"]
            diff_AL = np.dot(dZ, W.T)
    return layer_grads

def update_NN_param(nn_params, layer_grads, lr):
    for l in range(1, (len(nn_params) // 2 ) + 1):
        lr_gradW = lr * layer_grads[f"dW{l}"]
        lr_gradb = lr * layer_grads[f"db{l}"]
        nn_params[f"W{l}"] = nn_params[f"W{l}"] - lr_gradW
        nn_params[f"b{l}"] = nn_params[f"b{l}"] - lr_gradb
    return nn_params

def  train_nn_model_custom(minibatches, layer_dims, lr, num_epochs, val_minibatches):
    nn_params = intialize_NN_params_xavier(layer_dims)
    for epoch in range(num_epochs):
        start_time = time.time()  # Start time for the epoch
        costs = []
        for inputs_X, target in minibatches:
            target = target[... , np.newaxis]
            AL, caches = forward_propaga(inputs_X, nn_params)
            loss = compute_cross_entropy_loss(AL, target)
            costs.append(loss)
            layer_grads = backward_propaga(inputs_X, target, nn_params, caches)
            nn_params = update_NN_param(nn_params, layer_grads, lr)
        avg_loss = np.average(costs)
        
        # Validation accuracy calculation
        # if val_minibatches:
        val_acc = calculate_accuracy(val_minibatches, nn_params)

        end_time = time.time()  # End time for the epoch
        epoch_time = end_time - start_time

        print(f"Epoch {epoch}, Loss: {avg_loss}, Val Accuracy: {val_acc}, Time: {epoch_time:.2f}s")
    return nn_params

def calculate_accuracy(minibatches, nn_params):
    print("hi")
    correct_preds = 0
    total_preds = 0
    for inputs_X, target in minibatches:
        target = target[..., np.newaxis]
        AL, _ = forward_propaga(inputs_X, nn_params)
        predictions = (AL > 0.5).astype(int)
        correct_preds += np.sum(predictions == target)
        total_preds += target.shape[0]
    accuracy = correct_preds / total_preds
    print(accuracy)
    return accuracy

def format_NN_parameters(nn_params):
    formatted_params = {"weights": {}, "bias": {}}
    for l in range(1, (len(nn_params) // 2) + 1):
        formatted_params["bias"][f'fc{l}'] = nn_params[f'b{str(l)}']
        formatted_params["bias"][f'fc{l}'] = formatted_params["bias"][f'fc{l}'].reshape(-1)
        formatted_params["weights"][f'fc{l}'] = nn_params[f'W{str(l)}']
    return formatted_params

def date_loading(root_dir, batch_size, mode='train'):
    csv = os.path.join(root_dir, f"{mode}.csv")
    # if mode == "val":
    #      csv = os.path.join(root_dir, "test.csv")
    dataset = preprocessor.CustomImageDataset(root_dir=root_dir, csv=csv, transform=preprocessor.numpy_transform)
    dataloader = preprocessor.DataLoader(dataset, batch_size=batch_size)
    if mode == "val":
        for images, labels in dataloader:
            print(images.shape)  # Should be [batch_size, 625]
            print(labels.shape) 
    return dataloader


def bi_classification(data_path):
    layers = [
        625, 512, 256, 128, 1
    ]
    no_of_epochs = 15
    learning_rate = 0.001
    batch_size = 256
    data_minibatches = date_loading(data_path, batch_size, mode='train')
    val_minibatches = date_loading(data_path, batch_size, mode='val')
    nn_params = train_nn_model_custom(data_minibatches, layers, learning_rate, no_of_epochs, val_minibatches)
    formatted_params = format_NN_parameters(nn_params)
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

if __name__ == "__main__":
    arguments = parse_manual_args(sys.argv[1:])
    dataset_root = arguments.get('dataset_root')
    weights_txt_path = arguments.get('save_weights_path')
    best_weights = bi_classification(dataset_root)
    with open(weights_txt_path, 'wb') as file:
        pickle.dump(best_weights, file)

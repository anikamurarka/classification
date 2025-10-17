
import os
import sys
import copy
import pickle
import numpy as np
import preprocessor


# initializing manual seed for same weights initialization
np.random.seed(0)

def sigmoid_activ(z):
    sig = 1 / (1 + np.exp(-z))
    return sig

def sigmoid_derivative(z):
    sig = sigmoid_activ(z)
    sig_dervi = sig * (1 - sig)
    return sig_dervi

def intialize_NN_params_xavier(layer_dimensions):
    nn_params = {}
    for l in range(1, len(layer_dimensions)):
        xavier_denominator = np.sqrt(2/layer_dimensions[l-1]).astype(np.float64)
        nn_params[f"W{l}"] = np.random.randn(layer_dimensions[l-1], 
                                              layer_dimensions[l])*xavier_denominator
        nn_params[f"b{l}"] = np.zeros((1, layer_dimensions[l]))
    return nn_params

def apply_softmax_activ(z):
    exponential_z = np.exp(z)
    soft_deno = np.sum(exponential_z, axis=1, keepdims=True)
    softmax_op = exponential_z / soft_deno
    return softmax_op

def forward_propaga(X, nn_parameters):
    caches = {}
    A = X
    L = len(nn_parameters) // 2 

    for l in range(1, L+1):
        Z = np.dot(A, nn_parameters[f"W{l}"]) + nn_parameters[f"b{l}"]
        if l == L:
            A = apply_softmax_activ(Z)
        else:
            A = sigmoid_activ(Z)
        caches[f"A{l}"] = A
        caches[f"Z{l}"] = Z

    return A, caches

def compute_loss_cross_entropy(nn_predictions, acutal_targets):
    dim_size = acutal_targets.shape[0]
    log_pred = np.log(nn_predictions)
    cross_loss = -np.sum(acutal_targets * log_pred) / dim_size
    return cross_loss

def softmax_derivative(A, Y):
    deriv =  A - Y
    return deriv

def backward_propaga(X, Y, nn_parameters, caches):
    m = X.shape[0]
    grads = {}
    finallayer_L = len(nn_parameters) // 2  
    AL = caches[f"A{finallayer_L}"]
    loop_range = range(1, finallayer_L + 1)
    for l in reversed(loop_range):
        if l != finallayer_L:
            sig_deriv = sigmoid_derivative(caches[f'Z{str(l)}'])
            dz_dot_w = np.dot(dZ,nn_parameters[f'W{str(l+1)}'].T)
            dZ = dz_dot_w * sig_deriv
        else:
            dZ = softmax_derivative(AL, Y)
        if l == 1:
            A_prev = X 
        else:
            A_prev = caches[f"A{l-1}"]
        grads[f"dW{l}"] = np.dot(A_prev.T, dZ) / m
        grads[f"db{l}"] = np.sum(dZ, axis=0, keepdims=True) / m
    return grads

def update_NN_param(nn_params, layer_grads, lr):
    for l in range(1, (len(nn_params) // 2 ) + 1):
        lr_gradW = lr * layer_grads[f"dW{l}"]
        lr_gradb = lr * layer_grads[f"db{l}"]
        nn_params[f"W{l}"] = nn_params[f"W{l}"] - lr_gradW
        nn_params[f"b{l}"] = nn_params[f"b{l}"] - lr_gradb
    return nn_params

def train_nn_model(minibatches,layer_dims,num_classes, lr, num_epochs):
    nn_parameters = intialize_NN_params_xavier(layer_dims)
    loop_range = range(num_epochs)
    for epoch in loop_range:
        costs_list = []
        for inputs_X, target in minibatches:
            target = np.eye(num_classes)[target]
            AL, caches = forward_propaga(inputs_X, 
                                         nn_parameters)
            loss = compute_loss_cross_entropy(AL, 
                                              target)
            costs_list.append(loss)
            grads = backward_propaga(inputs_X, 
                                     target, 
                                     nn_parameters, 
                                     caches)
            nn_parameters = update_NN_param(nn_parameters, 
                                            grads, 
                                            lr)
            # print("Batch loss", loss)
        print(f"Epoch {epoch} | Loss: {np.average(costs_list)}")
    return nn_parameters

def format_parameters(nn_parameters):
    formatted_params = {
        "weights": {}, 
        "bias": {}
        }
    for l in range(1, (len(nn_parameters) // 2) + 1):
        formatted_params["weights"][f'fc{l}'] = nn_parameters[f'W{str(l)}']
        formatted_params["bias"][f'fc{l}'] = nn_parameters[f'b{str(l)}'].reshape(-1)
    return formatted_params


def date_loading(root_dir, batch_size):
    
    mode = "train" 
    if mode == 'train': 
        csv = os.path.join(root_dir, "train.csv")

    elif mode == 'val':
        csv = os.path.join(root_dir, "val.csv")
    else:
        raise "pass valid dataloading mode: train or val"

    dataset = preprocessor.CustomImageDataset(root_dir=root_dir, csv = csv, transform=preprocessor.numpy_transform)
    dataloader = preprocessor.DataLoader(dataset, batch_size=batch_size)
    return dataloader



def train_multi_class_NN(data_path):
    layers = [625,512,256,128,8]
    lr = 0.001
    no_of_epochs = 5
    batch_size = 256
    num_classes = 8
    minibatches =  date_loading(data_path, batch_size)
    nn_parameters = train_nn_model (minibatches,layers,num_classes,lr,no_of_epochs)
    formatted_params = format_parameters(nn_parameters)
    return formatted_params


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



if __name__ == "__main__":
    arguments = custom_arg_parser(sys.argv[1:])
    dataset_root, weights_txt_path = arguments.get('dataset_root'), arguments.get('save_weights_path')
    # data = date_loading(dataset_root)
    weights = train_multi_class_NN(dataset_root)
    with open(weights_txt_path, 'wb') as file:
        pickle.dump(weights, file)

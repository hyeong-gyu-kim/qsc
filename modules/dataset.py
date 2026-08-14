from sklearn.datasets import make_moons, make_circles, load_iris, make_blobs
from pennylane import numpy as np
import pennylane as qml
import copy
import matplotlib.pyplot as plt
from tqdm import tqdm


def rbf_kernel(x1, x2, gamma):
    diff = x1 - x2
    return np.exp(-gamma * np.dot(diff, diff))

wires=4
dev = qml.device('default.qubit', wires=wires)
def feature_map_layer(x, layers):
    x1 = x[0]
    x2 = x[1]
    x3 = x[2]
    x4 = x[3]
    qml.RY(x1, wires=0)
    qml.RY(x2, wires=1)
    qml.RY(x3, wires=2)
    qml.RY(x4, wires=3)
    qml.CNOT([0,1])
    qml.CNOT([1,2])
    qml.CNOT([2,3])

@qml.qnode(dev)
def quantum_feature_map(x, layers=1):
    for _ in range(layers):
        feature_map_layer(x, layers)
    
    return qml.density_matrix(range(wires))
    
def quantum_kernel(x1, x2, layers=1):
    state1 = quantum_feature_map(x1, layers=layers)
    state2 = quantum_feature_map(x2, layers=layers)
    fidelity = qml.math.fidelity(state1, state2)
    
    return fidelity
    
def affinity_matrix(Xm, kernel='none', param=1):
    if kernel == 'rbf':
        kernel_func = rbf_kernel
    elif kernel == 'quant':
        kernel_func = quantum_kernel
    else:
        print('Select the kernel: rbf, quant')
        return 
        
    result_matrix = np.zeros((Xm[:,0].shape[0], Xm[:,0].shape[0]), dtype=complex)
    
    for i, xi in tqdm(enumerate(Xm), total=len(Xm), desc="Processing rows"):
        for j, xj in enumerate(Xm):
            if i == j:
                result_matrix[i,i] = 0
            else:
                result_matrix[i,j] = kernel_func(xi, xj, layers=param)

    return result_matrix

def laplacian_matrix(A):
    A_copy = copy.deepcopy(A)
    A_row = A.shape[0]
    if (A_row & (A_row - 1)) != 0 or A_row == 0:
        new_size = 1
        while new_size < A_row:
            new_size *= 2
        expanded_matrix = np.zeros((new_size, new_size), dtype=A.dtype)
        expanded_matrix[:A_row, :A_row] = A_copy
        A_copy = expanded_matrix

    D = np.diag(np.sum(A_copy, axis=1))
    D_inv_sqrt = np.diag(1/np.sqrt(np.diag(D)))
    #L = D - A_copy
    L = np.eye(A_copy.shape[0]) - D_inv_sqrt @ A_copy @ D_inv_sqrt

    return L, D
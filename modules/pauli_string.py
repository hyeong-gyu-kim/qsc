import pennylane as qml
from pennylane import numpy as np
from tqdm import tqdm
import itertools
import math
import gc
import torch
import concurrent.futures
import cupy as cp

I = cp.array([[1, 0],
              [0, 1]], dtype=cp.complex64)

X = cp.array([[0, 1],
              [1, 0]], dtype=cp.complex64)

Y = cp.array([[0, -1j],
              [1j, 0]], dtype=cp.complex64)

Z = cp.array([[1, 0],
              [0, -1]], dtype=cp.complex64)

def op_to_pauli_string(op, sys_size):
    num_qubits = int(np.ceil(np.log(sys_size)/np.log(2)))
    pauli_labels = {qml.Identity: "I", qml.PauliX: "X", qml.PauliY: "Y", qml.PauliZ: "Z"}
    pauli_str = ["I"] * num_qubits 

    for factor in op.obs:
        wire = factor.wires[0]
        pauli_str[wire] = pauli_labels[type(factor)]

    return "".join(pauli_str)

# T_g candidates
def getParameterizedGatePaulis(num_qubits):
    str_perm = []
    comb = list(itertools.combinations(list(range(num_qubits)), 2))
    
    # X ops.
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'X'
        str_perm.append(''.join(word))
    for xi in comb:
        word = list('I' * num_qubits)
        for j in xi:
            word[j] = 'X'
        str_perm.append(''.join(word))

    # Z ops.
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'Z'
        str_perm.append(''.join(word))
    for xi in comb:
        word = list('I' * num_qubits)
        for j in xi:
            word[j] = 'Z'
        str_perm.append(''.join(word))

    '''
    # Y ops.
    for xi in comb:
        word = list('I' * num_qubits)
        for j in xi:
            word[j] = 'Y'
        str_perm.append(''.join(word))
    '''

    return str_perm


def getCuratedRepPaulis(sys_size):
    global I, X, Y, Z
    num_qubits = int(math.log2(sys_size))
    
    paulis = ['I', 'X', 'Y', 'Z']
    str_perm = []

    # X ops.
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'X'
        str_perm.append(''.join(word))
    for i in range(num_qubits-1):
        word = list('X' + ('I' * (num_qubits)))
        word[i] = 'X'
        str_perm.append(''.join(word))
    
    # Z ops.
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'Z'
        str_perm.append(''.join(word))
    comb = list(itertools.combinations(list(range(num_qubits)), 2))
    for xi in comb:
        word = list('I' * num_qubits)
        for j in xi:
            word[j] = 'Z'
        str_perm.append(''.join(word))
    '''
    # Y ops.
    for i in range(num_qubits-1):
        word = list('Y' + ('I' * (num_qubits-1)))
        word[i+1] = 'Y'
        str_perm.append(''.join(word))
    '''


    return str_perm

def constructCuratedRepPaulis(sys_size):
    global I, X, Y, Z
    num_qubits = int(math.log2(sys_size))
    
    paulis = ['I', 'X', 'Y', 'Z']
    str_perm = []

    # X ops.
    # XIII ~ IIIX
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'X'
        str_perm.append(''.join(word))
    # XXII ~ XIIX
    for i in range(num_qubits-1):
        word = list('X' + ('I' * (num_qubits-1)))
        word[i+1] = 'X'
        str_perm.append(''.join(word))

    # Z ops.
    # IZII ~ IIIZ
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'Z'
        str_perm.append(''.join(word))
    # IZZI ~ IIZZ
    comb = list(itertools.combinations(list(range(num_qubits-1)), 2))
    for xi in comb:
        word = list('I' * (num_qubits-1))
        for j in xi:
            word[j] = 'Z'
        word.insert(0, 'I')
        str_perm.append(''.join(word))
    '''
    # Y ops.
    for i in range(num_qubits-1):
        word = list('Y' + ('I' * (num_qubits-1)))
        word[i+1] = 'Y'
        str_perm.append(''.join(word))
    '''
    
    rep_unis = []
    for i, xi in enumerate(str_perm):
        rep_uni = cp.eye(2)

        for j, xj in enumerate(xi):
            to_be_tensored = cp.eye(sys_size)
            if xj == 'I':
                to_be_tensored = I
            elif xj == 'X':
                to_be_tensored = X
            elif xj == 'Y':
                to_be_tensored = Y
            elif xj == 'Z':
                to_be_tensored = Z

            if j == 0:
                rep_uni = to_be_tensored
            else:
                rep_uni = cp.kron(rep_uni, to_be_tensored)

        rep_uni_cpu = rep_uni.get()
        del rep_uni
        gc.collect()

        rep_unis.append([xi, rep_uni_cpu])

    pauli_words = [i[0] for i in rep_unis]
    H = [i[1] for i in rep_unis]

    return pauli_words, H


def constructCuratedDoublePaulis(sys_size):
    global I, X, Y, Z
    num_qubits = int(math.log2(sys_size))
    
    paulis = ['I', 'X', 'Y', 'Z']
    str_perm = []

    # X ops.
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'X'
        str_perm.append(''.join(word))
    comb = list(itertools.combinations(list(range(num_qubits)), 2))
    for xi in comb:
        word = list('I' * num_qubits)
        for j in xi:
            word[j] = 'X'
        str_perm.append(''.join(word))
    
    # Z ops.
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'Z'
        str_perm.append(''.join(word))
    comb = list(itertools.combinations(list(range(num_qubits)), 2))
    for xi in comb:
        word = list('I' * num_qubits)
        for j in xi:
            word[j] = 'Z'
        str_perm.append(''.join(word))
    '''
    # Y ops.
    for i in range(num_qubits-1):
        word = list('Y' + ('I' * (num_qubits-1)))
        word[i+1] = 'Y'
        str_perm.append(''.join(word))
    '''
    
    rep_unis = []
    for i, xi in enumerate(str_perm):
        rep_uni = cp.eye(2)

        for j, xj in enumerate(xi):
            to_be_tensored = cp.eye(sys_size)
            if xj == 'I':
                to_be_tensored = I
            elif xj == 'X':
                to_be_tensored = X
            elif xj == 'Y':
                to_be_tensored = Y
            elif xj == 'Z':
                to_be_tensored = Z

            if j == 0:
                rep_uni = to_be_tensored
            else:
                rep_uni = cp.kron(rep_uni, to_be_tensored)

        rep_uni_cpu = rep_uni.get()
        del rep_uni
        gc.collect()

        rep_unis.append([xi, rep_uni_cpu])

    pauli_words = [i[0] for i in rep_unis]
    H = [i[1] for i in rep_unis]

    return pauli_words, H
from pennylane import numpy as np
import math
import cupy as cp
import itertools
import concurrent.futures
import torch
import gc
from tqdm import tqdm

I = cp.array([[1, 0],
              [0, 1]], dtype=cp.complex64)

X = cp.array([[0, 1],
              [1, 0]], dtype=cp.complex64)

Z = cp.array([[1, 0],
              [0, -1]], dtype=cp.complex64)

def swap_bits(k, i, j):
    """
    Swap bits at positions i and j in integer k.
    """
    bit_i = (k >> i) & 1
    bit_j = (k >> j) & 1

    # If the bits are the same, no need to swap
    if bit_i == bit_j:
        return k
    else:
        # Create a bitmask where bits i and j are ones
        bitmask = (1 << i) | (1 << j)
        # Toggle bits i and j
        return k ^ bitmask

def swap_gate(n, i, j):
    """
    Construct the SWAP gate matrix for qubits i and j in an n-qubit system.
    """
    dim = 2 ** n
    swap_matrix = np.zeros((dim, dim), dtype=int)
    for k in range(dim):
        swapped = swap_bits(k, i, j)
        swap_matrix[swapped, k] = 1
    return swap_matrix

def constructSWAPUnitaries(sys_size):
    sys_size = int(np.ceil(np.log(sys_size)/np.log(2)))
    swap_gates = {}
    for i in range(sys_size):
        for j in range(i + 1, sys_size):
            gate = swap_gate(sys_size, i, j)
            swap_gates[(i, j)] = gate

    swap_gates[(-1,-1)] = np.eye(2 ** sys_size)
    return swap_gates.values()

def constructPeriodicSWAPUnitaries(sys_size):
    index_combs = []
    swap_unis = []

    for i in range(sys_size // 2):
        comb = [i,(i+ sys_size // 2) % sys_size]
        index_combs.append(comb)
    #print(index_combs)

    swap_unis.append(np.eye(sys_size))
    for i, xi in enumerate(index_combs):
        swap_uni = np.zeros((sys_size, sys_size))
        for j in range(sys_size):
            if j in xi:
                swap_uni[xi[0],xi[1]] = 1
                swap_uni[xi[1],xi[0]] = 1
            else:
                swap_uni[j,j] = 1
        swap_unis.append(swap_uni)

    return swap_unis

def constructWeightAddingUnitaries(sys_size):
    if sys_size & (sys_size - 1) != 0:
        raise ValueError("sys_size는 2의 거듭제곱이어야 합니다.")
    n_bits = sys_size.bit_length() - 1
    U_g = []
    for k in range(n_bits):
        perm = np.zeros((sys_size, sys_size), dtype=int)
        for i in range(sys_size):
            j = i ^ (1 << k)
            perm[i, j] = 1
        U_g.append(perm)
    return U_g

def constructCuratedRepPaulis(sys_size):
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
        word = list('X' + ('I' * (num_qubits-1)))
        word[i+1] = 'X'
        str_perm.append(''.join(word))
    
    # Z ops.
    for i in range(num_qubits-1):
        word = list('I' * num_qubits)
        word[i+1] = 'Z'
        str_perm.append(''.join(word))
    comb = list(itertools.combinations(list(range(num_qubits-1)), 2))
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

    print(pauli_words)

    return pauli_words, H

def constructCuratedDoublePaulis(sys_size):
    global I, X, Y, Z
    num_qubits = int(math.log2(sys_size))
    
    paulis = ['I', 'X', 'Y', 'Z']
    str_perm = []

    # X ops
    # XIII ~ IIIX
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'X'
        str_perm.append(''.join(word))
    # XXII ~ IIXX
    comb = list(itertools.combinations(list(range(num_qubits)), 2))
    for xi in comb:
        word = list('I' * num_qubits)
        for j in xi:
            word[j] = 'X'
        str_perm.append(''.join(word))

    # Z ops.
    # ZIII ~ IIIZ
    for i in range(num_qubits):
        word = list('I' * num_qubits)
        word[i] = 'Z'
        str_perm.append(''.join(word))
    # ZZII ~ IIZZ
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
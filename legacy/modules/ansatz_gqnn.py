from modules.pauli_string import getParameterizedGatePaulis, getCuratedRepPaulis
from functools import reduce
import pennylane as qml
from pennylane import numpy as np
from tqdm import tqdm

def formulateParameters(num_qubits, twirled_op_dict, parameters, layers, U_g):
    str_perm_Tg = getParameterizedGatePaulis(num_qubits=num_qubits)
    str_perm_H = getCuratedRepPaulis(sys_size=2**num_qubits)
    layer_block_size = int(len(parameters)/(layers))

    print('str_perm_Tg', str_perm_Tg)
    print('str_perm_H', str_perm_H)

    if len(str_perm_H) != layer_block_size:
        print('Warning! Parameter array size doesn\'t match!')

    input_var_dict_set = []
    output_var_dict_set = []

    # parameters = ['XI_coeff_l1', 'IX_coeff_l1', ... , 'XI_coeff_l2', ... H coeffs]
    for l in range(layers):
        input_var_dict_set.append(dict(zip(str_perm_H, parameters[l * layer_block_size:(l+1) * layer_block_size])))
        output_var_dict_set.append(dict(zip(str_perm_Tg, [0] * len(str_perm_Tg))))

    # input_var_dict_set = [{XI:XI_coeff_l1, ...}, {XI:XI_coeff_l2, ...}, ... ]
    for l in range(layers):
        # trield_op_dict = {'XI':{'IX':1.0, 'XI':1.0}, ...}
        for twirled_word, twirled_result in twirled_op_dict.items():
            # twirled_result = {'XI':1.0, 'XI':1.0}
            for word, coeff in twirled_result.items():           
                # l번째 레이어의 'XI' += 1.0 * l번째 레이어 입력 param의 H = 'XI' 에 대응되는 변수
                output_var_dict_set[l][word] += coeff * input_var_dict_set[l][twirled_word] / len(U_g)

    return output_var_dict_set

def ansatz_gqnn(params, num_qubits, twriled_op_dict, layers, wires):
    params_dict_set = formulateParameters(num_qubits=num_qubits, twirled_op_dict=twriled_op_dict,  parameters=params, layers=layers)
    
    for layer in range(layers):
        params_dict = params_dict_set[layer]
        for word, coeff in params_dict.items():
            qml.PauliRot(params_dict[word], word, wires=wires)

def cost_fn_twirl(params, n_qubits, n_layers, device):
    wires = device.wires.tolist()
    @qml.qnode(device)
    def circuit(params):
        ansatz_gqnn(params, n_qubits, n_layers, wires)
        
        H = np.zeros((2 ** n_qubits, 2 ** n_qubits))
        H[0, 0] = 1
        return qml.expval(qml.Hermitian(H, wires))
        
    return circuit(params)
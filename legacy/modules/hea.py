import pennylane as qml
from pennylane import numpy as np

class HEA:
    def __init__(self, layers, num_qubits, num_circuit):
        self._layers = layers
        self._num_qubits = num_qubits
        self._num_circuit = num_circuit
        self.setCircuitFunction(num_circuit)

        if num_circuit == 10:
           self._layers += 1 

    def getParamSize(self, circuit_num):
        circuit_param_sizes = {
            1: self._num_qubits * 2,
            2: self._num_qubits * 2,
            3: self._num_qubits * 2 + (self._num_qubits-1),
            4: self._num_qubits * 2 + (self._num_qubits-1),
            5: self._num_qubits * 4 + (self._num_qubits-1) * (self._num_qubits),
            6: self._num_qubits * 4 + (self._num_qubits-1) * (self._num_qubits),
            7: self._num_qubits * 4 + (self._num_qubits-1),
            8: self._num_qubits * 4 + (self._num_qubits-1),
            9: self._num_qubits,
            10: self._num_qubits, # need post-process
            11: self._num_qubits * 3,
            12: self._num_qubits * 3,
            13: self._num_qubits * 4,
            14: self._num_qubits * 4,
            15: self._num_qubits * 2,
            16: self._num_qubits * 2 + (self._num_qubits-1),
            17: self._num_qubits * 2 + (self._num_qubits-1),
            18: self._num_qubits * 3,
            19: self._num_qubits * 3
        }
        return circuit_param_sizes[circuit_num]
    
    def setCircuitFunction(self, circuit_num):
        circuit_list = {
            1:self.circuit01,
            2:self.circuit02,
            3:self.circuit03,
            4:self.circuit04,
            5:self.circuit05,
            6:self.circuit06,
            7:self.circuit07,
            8:self.circuit08,
            9:self.circuit09,
            10:self.circuit10,
            11:self.circuit11,
            12:self.circuit12,
            13:self.circuit13,
            14:self.circuit14,
            15:self.circuit15,
            16:self.circuit16,
            17:self.circuit17,
            18:self.circuit18,
            19:self.circuit19
        }
        self._circuit_function = circuit_list[circuit_num]

    def runCircuitFunction(self, params):
        return self._circuit_function(params)
    
    def circuit01(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)

        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
    def circuit02(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1    
            for j in range(self._num_qubits -1,0,-1):
                qml.CNOT([j, j-1])
    def circuit03(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1    
            for j in range(self._num_qubits -1,0,-1):
                qml.CRZ(params[idx], [j, j-1])
                idx += 1
    def circuit04(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1    
            for j in range(self._num_qubits -1,0,-1):
                qml.CRX(params[idx], [j, j-1])
                idx += 1
    def circuit05(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for t in range(self._num_qubits-1, -1, -1):
                for j in range(self._num_qubits -1, -1, -1):
                    if t == j:
                        continue
                    qml.CRZ(params[idx], [t, j])
                    idx += 1
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
    def circuit06(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for t in range(self._num_qubits-1, -1, -1):
                for j in range(self._num_qubits -1, -1, -1):
                    if t == j:
                        continue
                    qml.CRX(params[idx], [t, j])
                    idx += 1
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
    def circuit07(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for j in range(self._num_qubits -1, -1, -2):
                if j == 0:
                    continue
                qml.CRZ(params[idx], [j, j-1])
                idx += 1

            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for j in range(self._num_qubits -2, -1, -2):
                if j == 0:
                    continue
                qml.CRZ(params[idx], [j, j-1])
                idx += 1            
    def circuit08(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for j in range(self._num_qubits -1, -1, -2):
                if j == 0:
                    continue
                qml.CRX(params[idx], [j, j-1])
                idx += 1

            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for j in range(self._num_qubits -2, -1, -2):
                if j == 0:
                    continue
                qml.CRX(params[idx], [j, j-1])
                idx += 1       
    def circuit09(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.Hadamard(wires=i)
            for j in range(self._num_qubits -1, 0, -1):
                qml.CZ([j, j-1])
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
    def circuit10(self, params):
        layer_param_size = self.getParamSize(self._num_circuit) 
        total_param_size = (self._layers) * layer_param_size 
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        for l in range(self._layers):
            idx = (l * layer_param_size)
            for j in range(self._num_qubits):
                if l == 0:
                    break
                qml.CZ([self._num_qubits - 1 - j, (self._num_qubits - 2 - j) % (self._num_qubits)])
            for i in range(self._num_qubits):
                qml.RY(params[idx], wires=i)
                idx += 1
    def circuit11(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        couple1 = tuple((i, i+1) for i in range(0, self._num_qubits, 2) if i+1 < self._num_qubits)
        couple2 = tuple((couple1[i][1], couple1[i+1][0]) for i in range(len(couple1)-1))

        for l in range(self._layers):
            idx = l * layer_param_size
            for i, xi in enumerate(couple1):
                qml.RY(params[idx], wires=xi[0])
                idx += 1
                qml.RY(params[idx], wires=xi[1])
                idx += 1
                qml.RZ(params[idx], wires=xi[0])
                idx += 1
                qml.RZ(params[idx], wires=xi[1])
                idx += 1
                qml.CNOT([xi[1], xi[0]])

            for i, xi in enumerate(couple2):
                qml.RY(params[idx], wires=xi[0])
                idx += 1
                qml.RY(params[idx], wires=xi[1])
                idx += 1
                qml.RZ(params[idx], wires=xi[0])
                idx += 1
                qml.RZ(params[idx], wires=xi[1])
                idx += 1
                qml.CNOT([xi[1], xi[0]])
    def circuit12(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        couple1 = tuple((i, i+1) for i in range(0, self._num_qubits, 2) if i+1 < self._num_qubits)
        couple2 = tuple((couple1[i][1], couple1[i+1][0]) for i in range(len(couple1)-1))

        for l in range(self._layers):
            idx = l * layer_param_size
            for i, xi in enumerate(couple1):
                qml.RY(params[idx], wires=xi[0])
                idx += 1
                qml.RY(params[idx], wires=xi[1])
                idx += 1
                qml.RZ(params[idx], wires=xi[0])
                idx += 1
                qml.RZ(params[idx], wires=xi[1])
                idx += 1
                qml.CZ([xi[1], xi[0]])

            for i, xi in enumerate(couple2):
                qml.RY(params[idx], wires=xi[0])
                idx += 1
                qml.RY(params[idx], wires=xi[1])
                idx += 1
                qml.RZ(params[idx], wires=xi[0])
                idx += 1
                qml.RZ(params[idx], wires=xi[1])
                idx += 1
                qml.CZ([xi[1], xi[0]])
    def circuit13(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        couple1 = [(x, (x - (self._num_qubits - 1)) % self._num_qubits) for x in range(self._num_qubits-1, -1, -1)]
        couple2 = [(x, (x - 1) % self._num_qubits) for x in [self._num_qubits-1] + list(range(self._num_qubits-1))]

        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RY(params[idx], wires=i)
                idx +=1
            for i, xi in enumerate(couple1):
                qml.CRZ(params[idx], wires=[xi[0], xi[1]])
                idx += 1
            for i in range(self._num_qubits):
                qml.RY(params[idx], wires=i)
                idx +=1
            for i, xi in enumerate(couple2):
                qml.CRZ(params[idx], wires=[xi[0], xi[1]])
                idx += 1
    def circuit14(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        couple1 = [(x, (x - (self._num_qubits - 1)) % self._num_qubits) for x in range(self._num_qubits-1, -1, -1)]
        couple2 = [(x, (x - 1) % self._num_qubits) for x in [self._num_qubits-1] + list(range(self._num_qubits-1))]

        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RY(params[idx], wires=i)
                idx +=1
            for i, xi in enumerate(couple1):
                qml.CRX(params[idx], wires=[xi[0], xi[1]])
                idx += 1
            for i in range(self._num_qubits):
                qml.RY(params[idx], wires=i)
                idx +=1
            for i, xi in enumerate(couple2):
                qml.CRX(params[idx], wires=[xi[0], xi[1]])
                idx += 1
    def circuit15(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )
        
        couple1 = [(x, (x - (self._num_qubits - 1)) % self._num_qubits) for x in range(self._num_qubits-1, -1, -1)]
        couple2 = [(x, (x - 1) % self._num_qubits) for x in [self._num_qubits-1] + list(range(self._num_qubits-1))]

        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RY(params[idx], wires=i)
                idx +=1
            for i, xi in enumerate(couple1):
                qml.CNOT(wires=[xi[0], xi[1]])
            for i in range(self._num_qubits):
                qml.RY(params[idx], wires=i)
                idx +=1
            for i, xi in enumerate(couple2):
                qml.CNOT(wires=[xi[0], xi[1]])
    def circuit16(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )

        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for j in range(self._num_qubits -1, -1, -2):
                if j == 0:
                    continue
                qml.CRZ(params[idx], [j, j-1])
                idx += 1
            for j in range(self._num_qubits -2, -1, -2):
                if j == 0:
                    continue
                qml.CRZ(params[idx], [j, j-1])
                idx += 1  
    def circuit17(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )

        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for j in range(self._num_qubits -1, -1, -2):
                if j == 0:
                    continue
                qml.CRX(params[idx], [j, j-1])
                idx += 1
            for j in range(self._num_qubits -2, -1, -2):
                if j == 0:
                    continue
                qml.CRX(params[idx], [j, j-1])
                idx += 1  
    def circuit18(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )

        couple = [(x, (x - (self._num_qubits - 1)) % self._num_qubits) for x in range(self._num_qubits-1, -1, -1)]

        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for i, xi in enumerate(couple):
                qml.CRZ(params[idx], wires=[xi[0], xi[1]])
                idx += 1
    def circuit19(self, params):
        layer_param_size = self.getParamSize(self._num_circuit)
        total_param_size = self._layers * layer_param_size
        input_param_size = len(params)
        
        if input_param_size != total_param_size:
            raise Exception(
                f'Parameter size not matched. Required: {total_param_size}, Received: {input_param_size}'
            )

        couple = [(x, (x - (self._num_qubits - 1)) % self._num_qubits) for x in range(self._num_qubits-1, -1, -1)]

        for l in range(self._layers):
            idx = l * layer_param_size
            for i in range(self._num_qubits):
                qml.RX(params[idx], wires=i)
                idx += 1
            for i in range(self._num_qubits):
                qml.RZ(params[idx], wires=i)
                idx += 1
            for i, xi in enumerate(couple):
                qml.CRZ(params[idx], wires=[xi[0], xi[1]])
                idx += 1
"""Independent SDK check in a separate Python process. Never contacts hardware."""
import sys
from pathlib import Path
import json
if len(sys.argv)>1:
    sys.path.insert(0,sys.argv[1])
import numpy as np
import pennylane as qml
import qiskit
from qiskit.quantum_info import Statevector, Pauli

D = Path(__file__).resolve().parent
edges = [(0,1),(1,2),(2,3),(3,0)]


@qml.qnode(qml.device('default.qubit',wires=4))
def circuit(x):
    for j in range(4):
        qml.RY(x[j],wires=j)
    for pair in edges:
        qml.CZ(wires=pair)
    for j in range(4):
        qml.RY(x[j+4],wires=j)
    return qml.state()


def test(x,real,observable):
    qc = qiskit.QuantumCircuit(4)
    for j in range(4):
        qc.ry(x[j],3-j)
    for j,k in edges:
        qc.cz(3-j,3-k)
    for j in range(4):
        qc.ry(x[j+4],3-j)
    q = Statevector.from_instruction(qc)
    obs = [q.expectation_value(Pauli('I'*j+b+'I'*(3-j))) for b in 'ZX' for j in range(4)]
    return [np.max(abs(real-circuit(x))),np.max(abs(real-q.data)),np.max(abs(observable-obs))]


if __name__=='__main__':
    rows = []
    for k in range(5):
        z = np.load(D/'results'/f'check{k}.npz')
        rows.extend(test(*args) for args in zip(z['angles'],z['state'],z['observable']))
    assert np.max(rows)<1.e-10 and len(rows)==20
    result = dict(qiskit=qiskit.__version__,pennylane=qml.__version__,numpy=np.__version__,
                  cases=len(rows),max_abs=dict(zip(['PL','Qiskit','observables'],np.max(rows,axis=0).tolist())))
    print(result)
    (D/'sdk_check.json').write_text(json.dumps(result,indent=2))

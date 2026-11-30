"""
Unit tests for the :mod:`pennylane.io.qasm_interpreter` module.
"""


import pytest
from pathlib import Path


from pennylane import (
    CH,
    CNOT,
    CRX,
    CRY,
    CRZ,
    CSWAP,
    CY,
    CZ,
    RX,
    RY,
    RZ,
    SWAP,
    SX,
    U1,
    U2,
    U3,
    GlobalPhase,
    Hadamard,
    Identity,
    PauliX,
    PauliY,
    PauliZ,
    PhaseShift,
    S,
    T,
    Toffoli,
    device,
    measure,
    probs,
    qnode,
)


try:
    pytest.importorskip("openqasm3")

    from openqasm3.parser import parse

    from pennylane.io.qasm_interpreter import (  # pylint: disable=ungrouped-imports
        Context,
        QasmInterpreter,
        Variable,
        _get_bit_type_val,
        _rotate,
        preprocess_operands,
    )
except (ModuleNotFoundError, ImportError) as import_error:
    pass


@pytest.mark.external
class TestMeasurementReset:



    def test_combine_processing_functions(self):
        # parse the QASM
        ast = parse(
            Path(__file__).with_name("add_multiple_measurements.qasm").read_text(),
            permissive=True,
        )

        results = {
            "res_1": None,
            "res_2": None,
            "res_3": None,
        }

        @qnode(device("flagquantum.qubit", wires=[0, 1, 2]))
        def add_meas(results):
            m1 = measure(0)
            m2 = measure(1)
            m = m1 + m2
            results["res_1"] = m1.processing_fn(1)
            results["res_2"] = m2.processing_fn(2)
            results["res_3"] = m.processing_fn(1, 2)
            return probs(0)

        context = QasmInterpreter().interpret(ast, context={"name": "add_meas", "wire_map": None})

        add_meas(results)

        assert results["res_1"] == context.vars["c"].val.processing_fn(1) == 1
        assert results["res_2"] == context.vars["d"].val.processing_fn(2) == 2
        assert results["res_3"] == context.vars["res"].val.processing_fn(1, 2) == 3

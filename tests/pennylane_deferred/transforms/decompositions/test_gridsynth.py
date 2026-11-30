# Copyright 2018-2023 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Test for gridsynth (not implemented in tape)."""


import pytest


import pennylane as qp


def _specs_t_count(method):
    """T-count that specs reports for one rotation synthesized with ``method``."""

    @qp.qjit(capture=True, target="mlir")
    @qp.transforms.gridsynth(epsilon=1e-6, method=method)
    @qp.qnode(qp.device("null.qubit", wires=1))
    def circuit(x: float):
        qp.RZ(x, 0)
        return qp.expval(qp.Z(0))

    resources = qp.specs(circuit, level="user")(1.1).resources.quantum_operations
    assert "RZ" not in resources
    return resources["T"]


@pytest.mark.catalyst
def test_mixed_method_halves_t_count_in_specs():
    """Test that specs reports roughly half the T gates for the mixed method at the same
    epsilon, using the resource hints of the gridsynth pass."""
    assert _specs_t_count("mixed") < 0.6 * _specs_t_count("deterministic")


@pytest.mark.catalyst
def test_mixed_fallback_method_reduces_t_count_in_specs():
    """Test that specs reports roughly half the T gates for the mixed fallback method compared
    to the mixed method at the same epsilon."""
    assert _specs_t_count("mixed-fallback") < 0.6 * _specs_t_count("mixed")

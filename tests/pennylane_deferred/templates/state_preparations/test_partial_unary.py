# Copyright 2026 Xanadu Quantum Technologies Inc.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Unit tests for the PartialUnaryStatePreparation template.
"""


import numpy as np
import pytest


import pennylane as qp
from pennylane.decomposition import list_decomps
from pennylane.math import binary_matrix_rank, ceil_log2
from pennylane.templates.state_preparations.partial_unary import (
    PartialUnaryStatePreparation,
    PUIsometryFinder,
    _find_affine_subspace_isometry,
    _is_affine_subspace,
    _partial_unary_dense_state,
    _partial_unary_state_prep_core,
    _partial_unary_state_prep_resources,
)


def assert_pui_correctness(rule, coefficients, indices, wire_specs):
    """Run a correctness test for PartialUnaryStatePreparation that checks that the correct
    state is being prepared."""
    wires, work_wires, num_device_wires = wire_specs
    num_wires = len(wires)
    num_work_wires = len(work_wires)

    @qp.qnode(qp.device("lightning.qubit", wires=num_device_wires))
    @qp.transforms.resolve_dynamic_wires(min_int=num_wires + num_work_wires)
    def func():
        # Make sure that the output state length is at least 2**num_wires
        rule(coefficients, wires=wires, indices=indices, work_wires=work_wires)
        return qp.state()

    # run test once with qjit, once without
    for _qjit in [False, True]:
        if _qjit:
            from catalyst.device.decomposition import catalyst_decompose

            gate_set = {
                "MultiplexerStatePreparation",
                "ForLoop",
                "Cond",
                "CNOT",
                "PauliX",
                "MultiControlledX",
                "QROM",
            }
            func = qp.qjit(
                catalyst_decompose(func, capabilities=None, target_gates=gate_set), capture=False
            )

        out_state = func()
        # We infer the total and aux wire counts from the state shape, because small-scale
        # edge cases often have fewer work wires than the general case.
        num_all_used_wires = ceil_log2(out_state.shape[0])
        num_aux_wires = num_all_used_wires - num_wires
        for _ in range(num_aux_wires):
            assert np.allclose(out_state[1::2], 0.0)
            out_state = out_state[::2]
        # Arrange state vector for the custom randomized target wire ordering
        out_state = qp.math.expand_vector(out_state, range(num_wires), wires)
        assert np.allclose([out_state[key] for key in indices], coefficients)


class TestPartialUnaryStatePreparation:
    """Test the quantum template ``PartialUnaryStatePreparation``."""


    def make_random_data(self, num_wires, num_entries, seed):
        """Produce some random input data for ``PartialUnaryStatePreparation`` with given specs."""
        rng = np.random.default_rng(seed)
        coefficients = rng.random(num_entries)
        coefficients /= np.linalg.norm(coefficients)
        indices = tuple(rng.choice(2**num_wires, size=num_entries, replace=False))
        return coefficients, indices


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "provide_work_wires",
        [
            pytest.param(
                False,
                marks=pytest.mark.pl2do(
                    reason="Dynamic wire allocation together with for_loop iteration (used in QROM) is not supported yet. See epic [sc-130789]"
                ),
            ),
            True,
        ],
    )
    @pytest.mark.parametrize(
        "num_wires,num_entries",
        [
            (3, 1),
            (3, 2),
            (3, 3),
            (4, 3),
            (4, 15),
            (5, 4),
            (5, 21),
            (7, 63),
            (8, 32),
            (12, 128),
            (14, 16),
        ],
    )
    def test_decomposition_prepares_state(self, num_wires, num_entries, seed, provide_work_wires):
        """Test that the decomposition of PartialUnaryStatePreparation actually prepares the desired state."""
        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)
        needed_work_wires = max(qp.math.ceil_log2(num_entries) - 1, 1)
        if provide_work_wires:
            num_work_wires = needed_work_wires
        else:
            num_work_wires = 0

        wires = list(range(num_wires))
        rng = np.random.default_rng(seed)
        rng.shuffle(wires)

        work_wires = list(range(num_wires, num_wires + num_work_wires))
        rng.shuffle(work_wires)
        op = PartialUnaryStatePreparation(coefficients, wires, indices, work_wires)
        [rule] = list_decomps(PartialUnaryStatePreparation)
        assert rule.is_applicable(**op.arguments)

        wire_specs = wires, work_wires, num_wires + needed_work_wires
        assert_pui_correctness(rule, coefficients, indices, wire_specs)


    @pytest.mark.catalyst
    @pytest.mark.parametrize(
        "num_wires, num_entries, num_work_wires", [(7, 5, 15), (3, 2, 6), (4, 14, 8)]
    )
    def test_decomposition_correct_many_work(self, num_wires, num_entries, num_work_wires, seed):
        """Test that the decomposition of PartialUnaryStatePreparation actually
        prepares the desired state, also for too many work wires."""

        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)
        wires = list(range(num_wires))
        rng = np.random.default_rng(seed)
        rng.shuffle(wires)

        work_wires = list(range(num_wires, num_wires + num_work_wires))
        rng.shuffle(work_wires)
        op = PartialUnaryStatePreparation(coefficients, wires, indices, work_wires)

        [rule] = list_decomps(PartialUnaryStatePreparation)
        assert rule.is_applicable(**op.arguments)

        wire_specs = wires, work_wires, num_wires + num_work_wires
        assert_pui_correctness(rule, coefficients, indices, wire_specs)

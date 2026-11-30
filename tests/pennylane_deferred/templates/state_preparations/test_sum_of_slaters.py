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
Unit tests for the SumOfSlatersPrep template.
"""


import copy


import numpy as np
import pytest


import pennylane as qp
from pennylane import math
from pennylane.decomposition import list_decomps
from pennylane.math import binary_matrix_rank, ceil_log2
from pennylane.templates.state_preparations.sum_of_slaters import (
    SumOfSlatersPrep,
    _columns_differ,
    _find_ell,
    _find_single_w,
    _preprocess,
    _sos_encoding_size,
    _sos_state_prep,
    _sos_state_prep_with_wires,
    compute_sos_encoding,
    select_sos_rows,
)


class TestSumOfSlatersPrep:
    """Test the quantum template ``SumOfSlatersPrep``."""


    def make_random_data(self, num_wires, num_entries, seed):
        """Produce some random input data for ``SumOfSlatersPrep`` with given specs."""
        rng = np.random.default_rng(seed)
        coefficients = rng.random(num_entries)
        coefficients /= np.linalg.norm(coefficients)
        indices = tuple(rng.choice(2**num_wires, size=num_entries, replace=False))
        return coefficients, indices


    @pytest.mark.parametrize(
        "num_wires,num_entries",
        [(3, 1), (3, 2), (3, 3), (4, 3), (4, 15), (5, 4), (5, 21), (7, 63)],
    )
    def test_decomposition_prepares_state(self, num_wires, num_entries, seed):
        """Test that the decomposition of SumOfSlatersPrep actually prepares the desired state."""

        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)

        v_bits = math.int_to_binary(np.array(indices), num_wires).T
        if num_entries != 1:
            _, data = _preprocess(v_bits, range(num_wires))
            num_bits = data.r
        else:
            selector_ids, _ = select_sos_rows(v_bits)
            num_bits = len(selector_ids)

        # pylint: disable-next=protected-access
        sizes = SumOfSlatersPrep._required_register_sizes_from_nums(
            num_entries, num_bits, num_wires
        )

        all_wires = {}

        def _assign_conditionally(size, name, start):
            if size == 0:
                all_wires[name] = []
            else:
                all_wires[name] = list(range(start, (start := start + size)))
            return start

        start = _assign_conditionally(sizes["enumeration_wires"], "enumeration_wires", num_wires)
        start = _assign_conditionally(sizes["identification_wires"], "identification_wires", start)
        start = _assign_conditionally(sizes["qrom_work_wires"], "qrom_work_wires", start)
        start = _assign_conditionally(sizes["mcx_cache_wires"], "mcx_cache_wires", start)

        for rule in list_decomps(SumOfSlatersPrep):

            for aux_reg in list(all_wires.keys()):

                # we want to see that we can remove any auxilliary register and it will be automatically allocated
                temp_wires = copy.deepcopy(all_wires)
                del temp_wires[aux_reg]

                @qp.qnode(qp.device("lightning.qubit"))
                def func():
                    # Make sure that the output state length is at least 2**num_wires
                    qp.Identity(range(num_wires))
                    # pylint: disable-next=cell-var-from-loop
                    rule(coefficients, wires=range(num_wires), indices=indices, **temp_wires)
                    return qp.state()

                out_state = func()

                # We infer the total and aux wire counts from the state shape, because small-scale
                # edge cases often have fewer work wires than the general case.
                num_all_wires = ceil_log2(out_state.shape[0])
                num_aux_wires = num_all_wires - num_wires
                for _ in range(num_aux_wires):
                    assert np.allclose(out_state[1::2], 0.0), "\n".join(
                        [
                            f"{a} : {b}"
                            for a, b in zip(np.where(out_state)[0], out_state[np.where(out_state)])
                        ]
                    )
                    out_state = out_state[::2]
                assert np.allclose([out_state[key] for key in indices], coefficients)


    @staticmethod
    def force_powers_of_two(indices: tuple, num_wires: int) -> tuple:
        """Force a set of indices to contain all powers of two from 1 to 2**num_wires."""
        # This implementation feels somewhat complicated, but it works. It likely scales terribly.
        powers = {2**i for i in range(num_wires)}
        power_ids = []
        for i, idx in enumerate(indices):
            if idx in powers:
                power_ids.append(i)
                powers.remove(idx)

        new_indices = list(indices)  # Make mutable, indices is a tuple
        k = 0
        # Iterate over powers of two that are not yet in indices
        for power in powers:
            # Search for an index where there is no power of two yet
            while k in power_ids:
                k += 1
            # Insert the power of two in a spot where there isn't one yet.
            new_indices[k] = power
            # Increment k so we don't overwrite the just inserted value in the next iteration
            k += 1

        return tuple(new_indices)


    @pytest.mark.parametrize("num_wires,num_entries", [(7, 7), (8, 10)])
    def test_decomposition_prepares_state_non_id_encoding(self, num_wires, num_entries, seed):
        """Test that the decomposition of SumOfSlatersPrep actually prepares the desired state."""

        coefficients, indices = self.make_random_data(num_wires, num_entries, seed=seed)
        # Add indices (powers of two) that force many bits to be required,
        # avoiding the identity encoding case
        indices = self.force_powers_of_two(indices, num_wires)

        # Currently just one rule is implemented, but this test should pass for all decompositions
        for rule in list_decomps(SumOfSlatersPrep):

            @qp.qnode(qp.device("lightning.qubit"))
            def func():
                # Make sure that the output state length is at least 2**num_wires
                qp.Identity(range(num_wires))
                # pylint: disable-next=cell-var-from-loop
                rule(coefficients, wires=range(num_wires), indices=indices)
                return qp.state()

            out_state = func()

            # We infer the total and aux wire counts from the state shape, because small-scale
            # edge cases often have fewer work wires than the general case.
            num_all_wires = ceil_log2(out_state.shape[0])
            num_aux_wires = num_all_wires - num_wires
            for _ in range(num_aux_wires):
                assert np.allclose(out_state[1::2], 0.0), "\n".join(
                    [
                        f"{a} : {b}"
                        for a, b in zip(np.where(out_state)[0], out_state[np.where(out_state)])
                    ]
                )
                out_state = out_state[::2]
            assert np.allclose([out_state[key] for key in indices], coefficients)


    @pytest.mark.catalyst
    @pytest.mark.parametrize("force_non_id_encoding", (False, True))
    def test_qjit_on_subroutine(self, seed, force_non_id_encoding):
        """Test that the subroutine of the SumOfSlatersPrep decomposition
        that uses already allocated wires is qjit compatible."""

        seed += 1
        n = 8
        num_entries = 8
        wires = list(range(n))
        coefficients, indices = self.make_random_data(n, num_entries, seed=seed)
        if force_non_id_encoding:
            # Add indices (powers of two) that force many bits to be required,
            # avoiding the identity encoding case
            indices = self.force_powers_of_two(indices, n)

        v_bits = qp.math.int_to_binary(np.array(indices), n).T

        selected_wires, *data = _preprocess(v_bits, wires)
        sizes = SumOfSlatersPrep.required_register_sizes(indices, n)
        data = (coefficients, v_bits, *data)
        all_wires = qp.registers(sizes)
        all_wires["selected_wires"] = selected_wires

        @qp.qjit(capture=False)
        @qp.qnode(qp.device("lightning.qubit"))
        def func():
            _sos_state_prep_with_wires(data, **all_wires)
            return qp.probs(wires=wires)

        output = func()
        expected = np.zeros(2**n)
        for c, idx in zip(coefficients, indices, strict=True):
            expected[idx] = c**2

        assert np.allclose(output, expected)

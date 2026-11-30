# Copyright 2024 Xanadu Quantum Technologies Inc.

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
Tests for capturing measurements.
"""


import pytest


import pennylane as qp


jax = pytest.importorskip("jax")


pytestmark = [pytest.mark.jax, pytest.mark.capture]


class TestCounts:



    def test_qnode_integration(self):
        """Test that counts can integrate with capturing a qnode."""

        def w():
            @qp.qnode(qp.device("flagquantum.qubit", wires=2), shots=10)
            def c():
                return qp.counts(all_outcomes=True), qp.sample()

            r = c()
            assert isinstance(r, tuple)
            assert len(r) == 2
            assert isinstance(r[0], tuple)
            assert len(r[0]) == 2
            for i in (0, 1):
                assert r[0][i].shape == (4,)
                assert r[0][i].dtype == jax.numpy.int64

            assert r[1].shape == (10, 2)
            assert r[1].dtype == jax.numpy.int64

            return r

        jaxpr = jax.make_jaxpr(w)().jaxpr
        assert len(jaxpr.outvars) == 3


    def test_qnode_integration_mcms(self):
        """Test that counts can integrate with capturing a qnode."""

        def w():
            @qp.qnode(qp.device("flagquantum.qubit", wires=2), shots=10)
            def c():
                m0 = qp.measure(0)
                return qp.counts(m0), qp.sample()

            r = c()
            assert isinstance(r, tuple)
            assert len(r) == 2
            assert isinstance(r[0], tuple)
            assert len(r[0]) == 2
            for i in (0, 1):
                assert r[0][i].shape == (2,)
                assert r[0][i].dtype == jax.numpy.int64

            assert r[1].shape == (10, 2)
            assert r[1].dtype == jax.numpy.int64

            return r

        jaxpr = jax.make_jaxpr(w)().jaxpr
        assert len(jaxpr.outvars) == 3

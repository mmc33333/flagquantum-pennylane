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

"""Tests for the heterogeneous backline device."""


import pytest


import pennylane as qp


from pennylane.backline.device import Backline


def _nodes(n_coprocessors=1):
    ctrl = qp.Controller(name="controller-1")
    cops = tuple(
        qp.Coprocessor(
            name=f"coproc-{i}",
            coprocessor_fn=f"decoder-{i}",
            endpoint=qp.Endpoint("192.168.1.3", 18590),
        )
        for i in range(n_coprocessors)
    )
    return ctrl, cops


def _device(n_coprocessors=1):
    ctrl, cops = _nodes(n_coprocessors)
    return Backline(controller=ctrl, coprocessors=cops, transport="rdma")


class TestExecution:
    """Tests for the (absent) execution path."""


    def test_execute_not_implemented(self):
        with pytest.raises(NotImplementedError, match="Catalyst"):
            _device().execute([])

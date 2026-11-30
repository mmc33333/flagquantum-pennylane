# PennyLane 官方设备测试

本目录的 12 个 `test_*.py` 文件取自 PennyLane 提交 `bdcd5279e2936dbae1275d208147cc5e30153b12` 的 `pennylane/devices/tests/`。版权声明保留在各文件中，许可证见 [LICENSE](LICENSE)。

本地 [conftest.py](conftest.py) 将默认被测设备设为 `flagquantum.qubit`。官方用例中显式创建的 `default.qubit` 提供参考值。测试电路、期望值、容差和跳过条件均与上述上游提交一致。

在已安装对应版本 PennyLane 和 FlagQuantum 的环境里，从插件根目录运行以下命令。JAX 梯度用例还需要安装与该 PennyLane 版本兼容的 JAX（本次为 0.7.1）并启用 64 位精度（环境变量 `JAX_ENABLE_X64=1`）。

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests/pennylane_device
python -m pytest -q tests/pennylane_device --shots=10000
```

运行 `python -m pytest -q tests` 会同时收集这套官方测试和插件自身的 `test_device.py`。在命令末尾添加 `-rs` 可查看上游跳过各例的原因。

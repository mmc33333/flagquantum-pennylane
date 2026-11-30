# 在 NVIDIA GPU 上运行 flagquantum.qubit

安装插件后，用 `compute_device="cuda"` 选择 CUDA，省略时仍是原来的 CPU 设备。支持 `cuda:0` 这样的显式编号。要求 CUDA 版 PyTorch 能分配显存；找不到显卡会报错，不会改用 CPU 模拟。需要重新安装旧版插件以刷新设备入口。

```python
import torch
import pennylane as qml

dev = qml.device("flagquantum.qubit", wires=2, compute_device="cuda")
@qml.qnode(dev, interface="torch", diff_method="backprop")
def cost(theta):
    qml.RY(theta, 0)
    qml.CNOT([0, 1])
    return qml.expval(qml.Z(1))

theta = torch.tensor(0.4, device="cuda", dtype=torch.float64, requires_grad=True)
loss = cost(theta)
loss.backward()
print(loss, theta.grad)  # cos(0.4), -sin(0.4)，均在显卡上
```

**本机复跑**：进入插件目录，在 PowerShell 中运行下面的命令。该解释器使用独立安装的 GPU Torch，并只读引用工作区的两个上游源码和已有 Python 依赖。不要用会隐藏显卡的 `run_fq_cpu.sh` 启动 GPU 测试。

```powershell
$py = Join-Path $env:LOCALAPPDATA 'plfq-cuda-test/cu130/Scripts/python.exe'
$env:JAX_ENABLE_X64 = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
& $py -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
& $py -m pytest -q -rs -s tests/pennylane_deferred/gpu/test_gpu_torch.py tests/test_cuda_device.py
& $py -m pytest -q -p pytest_mock -p flaky.flaky_pytest_plugin tests/pennylane_device --device-kwargs compute_device=cuda
& $py -m pytest -q -p pytest_mock -p flaky.flaky_pytest_plugin tests/pennylane_device --shots=10000 --device-kwargs compute_device=cuda
```

**计算与返回位置**：FQ 的 PyTorch 后端在 GPU 上演化纯态；没有 Triton 时，complex64 使用 FQ 自己的 Torch CUDA 门运算。噪声通道和密度矩阵使用 FQ 的密度矩阵运算。有限 shots 在 GPU 上旋转测量基并采样，随后在主机整理分段、计数和样本。Torch 反向传播保留计算图；混合 CPU/CUDA 参数可以各自接收梯度。参数移位由 PennyLane 组织多次前向执行。伴随求导在 GPU 上做反向扫描，仅适用于支持的固定可观测量期望值和纯态电路。JAX/Autograd 的解析 backprop 由 FQ 在 GPU 上做前向，导数规则由各自的接口计算；本次没有使用 JAX CUDA 运行时。固定输入密度矩阵支持前向执行；不提供对输入密度矩阵本身的梯度。后选择已在纯态线路上验证，不支持与混态模式组合。

**实测记录（2026-11-27）**：RTX 4060 Laptop 8 GB，Windows，驱动 617.42，PyTorch 2.14.1+cu130，FlagQuantum 0.4.0，PennyLane 0.46.0-dev160。

| 测试范围 | 通过 | 跳过 | 失败 |
|---|---:|---:|---:|
| [原暂缓 GPU 文件 + 新增 CUDA 专项](tests/gpu_results/gpu-single.xml) | 26（8 + 18） | 1（需要两块 GPU） | 0 |
| [CUDA 通用设备：解析](tests/gpu_results/device-exact.xml) | 373 | 35 | 0 |
| [CUDA 通用设备：10,000 shots](tests/gpu_results/device-shots.xml) | 346 | 62 | 0 |
| 原 WSL CPU：三个插件测试文件 + 通用设备解析模式 | 428 | 35 | 0 |

跳过项未计通过。三份 XML 保留逐项结果和跳过原因。上表仅统计此前的专项与通用套件。另一次[历史 CPU 用例 CUDA 全量复测](../output/fq-cuda-matrix-2026-11-27/REPORT.md)覆盖 15,962 个原始 ID，未重跑上表的 GPU 套件：11,505 通过，3,980 跳过，406 预期失败，12 预期失败但实际通过，57 失败，2 项 JAX JIT 用例在隔离进程中异常退出，未记录 0 项。

**数值对照**：相同三比特线路与 PennyLane `default.qubit` 在 `shots=None` 下比较。表中为各自数组的实测最大绝对差。

| 精度 | 重复层数 | 态向量 | 概率 |
|---|---:|---:|---:|
| complex64 | 2 | 2.06e-8 | 4.91e-9 |
| complex64 | 12 | 1.06e-7 | 1.31e-7 |
| complex128 | 2 | 2.82e-17 | 1.39e-17 |
| complex128 | 12 | 2.48e-16 | 5.55e-17 |

这些数字描述以上电路，不是任意规模电路的误差上限。实现见 [设备分流](src/pennylane_flagquantum/dispatch.py)、[CUDA 设备](src/pennylane_flagquantum/cuda.py) 和 [FQ 状态演化](src/pennylane_flagquantum/cuda_state.py)。

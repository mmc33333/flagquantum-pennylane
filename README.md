# PennyLane–FlagQuantum 插件使用与源码导读

GPU 使用方法、单卡实测结果、梯度接口和数值误差见 [CUDA 指南](CUDA.md)。下文的历史测试记录主要描述 CPU 版本。

插件把 FlagQuantum（下文写作 FQ）注册成 PennyLane 的量子比特模拟设备。用户用 PennyLane 写门、测量和参数化线路，通过 `qml.device("flagquantum.qubit")` 选择 FQ 执行。当前验证最充分的配置是 **CPU + PyTorch + 状态向量**。

本文对应插件包 `0.1.0`，通用套件修复及回归测试存档至 `fa48c4f`。2026-11-25 的复测环境为 WSL Debian、PennyLane `0.46.0-dev160`、FlagQuantum `0.4.0`、PyTorch `2.14.1+cpu` 和 JAX `0.7.1`（启用 64 位精度）。

## 1. 从一条可以手算的线路开始

在已经能导入 PennyLane、FlagQuantum 和 PyTorch 的 Python 环境里，进入本插件目录，执行 `python -m pip install -e .`。安装后，PennyLane 就能按名称找到插件。下面的例子把比特命名为 `"a"` 和 `"b"`，方便跟踪它们进入 FQ 后的编号。

```python
import pennylane as qml

dev = qml.device("flagquantum.qubit", wires=["a", "b"])

@qml.qnode(dev, diff_method=None)
def bell():
    qml.Hadamard("a")
    qml.CNOT(wires=["a", "b"])
    return qml.probs(wires=["a", "b"]), qml.expval(qml.Z("a") @ qml.Z("b"))

probs, zz = bell()
print(probs)  # 约为 [0.5, 0, 0, 0.5]，顺序为 00、01、10、11
print(zz)     # 约为 1.0
```

两个比特总是同为 0 或同为 1，所以单个比特的读数是随机的，但两个 Z 测量值的乘积总为 +1。这里返回两个结果，可以同时检验门顺序、比特映射和测量结果的顺序。

## 2. 一条 PennyLane 线路怎样往返于 FQ

```mermaid
flowchart TD
    A["qml.device 根据插件名加载 FlagQuantumDevice"] --> B["QNode 把门、末端测量和 shots 记录成 QuantumScript"]
    B --> C["延迟中途测量 → 展开广播 → 分解门"]
    C --> D["execute 逐条处理电路，统一映射比特编号"]
    D --> E["普通执行：把门翻译成 FQ CircuitIR"]
    E --> F["精确计算：fq.run 返回测量值或状态向量"]
    E --> G["有限 shots：每组测量由 fq.run 返回一批样本"]
    D --> H["backprop：fq.Circuit 计算前向态，所选接口传播梯度"]
    F --> I["插件整理结果，PennyLane 恢复 QNode 返回结构"]
    G --> I
    H --> I
```

1. **按名称加载设备。** 安装包的 `pyproject.toml` 在 `pennylane.plugins` 组登记了 `flagquantum.qubit = pennylane_flagquantum.device:FlagQuantumDevice`。PennyLane 的 `device()` 读取入口、加载这个类，再用 `wires` 等参数构造实例。此时还没有运行量子线路。[插件注册](pyproject.toml) · [PennyLane 设备加载器](../pennylane/pennylane/devices/device_constructor.py)
2. **记录和预处理。** 调用 `bell()` 时，QNode 记录一条 `QuantumScript`（代码里叫 `tape`）。示例的 `operations` 是 H、CNOT，`measurements` 是概率和 ZZ 期望值，`shots` 表示精确计算。设备的 `preprocess_transforms()` 依次处理三件事：将依赖中途读数的操作改写为受控门，把广播参数展开成多条线路，把复杂门和态制备分解到插件能接收的门。[设备源码](src/pennylane_flagquantum/device.py)
3. **映射比特并翻译门。** `execute()` 按输入顺序把每条 tape 交给 `run_circuit()`。示例中 `"a" → 0`、`"b" → 1`，门与测量采用同一映射。普通执行把参数转成 NumPy，再由 `_gate_ir()` 单独拿出门，交给 `from_pennylane()` 生成 FQ 的指令表示 `CircuitIR`。于是 FQ 收到作用在 0 上的 H 和作用在 [0, 1] 上的 CNOT。插件对仅参与测量或空闲的比特补恒等门，使 FQ 知道完整寄存器的大小。[FQ 电路转换器](../FlagQuantum/flagquantum/ecosystem/pennylane/conversion.py)
4. **指定要读什么。** 末端测量和 shots 由插件另行处理。示例的 `_native_output()` 构造 `fq.probabilities(..., name="m0")` 和 `fq.expectation(..., name="m1")`。`_exact_results()` 把这两个输出请求、门指令和运行配置一起传给 `fq.run()`。FQ 用指定后端演化状态，返回可按名称读取的结果。[FQ 执行入口](../FlagQuantum/flagquantum/_api.py)
5. **恢复返回值。** 插件从 FQ 结果里按原顺序取出概率向量和期望值，普通执行将结果张量移到 CPU 并转为 NumPy。单个测量返回一个值，多个测量组成元组。再由 PennyLane 合并预处理拆开的线路、处理所选接口，恢复量子函数声明的返回结构。因此可以直接写 `probs, zz = bell()`。

### 精确结果和样本结果怎样读取

| 执行请求 | FQ 返回什么 | 插件怎样处理 |
|---|---|---|
| `shots=None`，所有输出都能直接请求 | 命名的概率、子系统密度矩阵或 Pauli 可观测量期望值 | 按测量顺序读取。同一哈密顿量的各 Pauli 项按原系数组合。 |
| `shots=None`，有测量需要从完整状态计算，如 `qml.var()` | 单次执行所得的态向量或密度矩阵 | 在同一份状态上按每个测量的基读取结果。含中途测量时有下述限制。 |
| 有限 shots，如 `1000` 或 `[100, 200]` | 每组兼容测量的一批计算基样本 | 先用 `split_non_commuting` 分组，再做测量基变换。同组共用样本。插件用各测量的 `process_samples()` 得到 `sample`、`counts`、`probs`、`expval` 或 `var`，最后合并各组。 |

**为什么有限 shots 需要转换？** PennyLane tape 上的 `tape.shots` 是 `Shots` 对象，可以描述多段采样。FQ 的 `fq.run(..., shots=...)` 接收整数。比如 `[100, 200]`，插件给每个测量组传 `shots=300`，再按 `tape.shots.bins()` 切成前 100 次和后 200 次，分别计算并返回。这样既保留 PennyLane 的分段结构，又保留同一组内逐次样本的关联。

### 中途测量和条件门怎样执行

```python
@qml.set_shots(32)
@qml.qnode(dev, diff_method=None)
def feedback():
    qml.Hadamard("a")
    bit = qml.measure("a", reset=True)
    qml.cond(bit, qml.X)("b")
    return qml.sample(bit), qml.sample(wires=["b", "a"])
```

对于这条线路，`_defer_mid_measurements()` 先调用 PennyLane 的延迟测量变换。变换用辅助比特保存 `"a"` 重置前的读数，再用保存的读数控制 `"b"` 上的 X。每次采样中，返回的 `bit` 都应等于同一行的 `"b"`，而 `"a"` 总是 0。回归测试逐次比较了这些读数。需要辅助线路时，插件可以复用未被线路占用的已声明比特，或为本次模拟扩充寄存器。读取全部用户线路时会排除额外的辅助比特。

此路径支持 `shots=None`、有限 shots、分段 shots、重置和重复测量。当前中途测量策略为 `deferred`，未接入 `one-shot`、`tree-traversal` 和 `postselect`。含中途测量的线路也不能直接返回完整纯态 `qml.state()`。[延迟测量变换](../pennylane/pennylane/transforms/defer_measurements.py) · [插件回归测试](tests/test_device.py)

## 3. 设备和参数

| 传给 `qml.device()` 的参数 | 默认值 | 含义与已验证范围 |
|---|---|---|
| `wires` | `None` | 可传数量（如 `3`，表示 0、1、2）或有序标签（如 `["a", "b"]`）。省略时从电路推断。若设备和电路均未指定任何比特，则执行时报错。 |
| `shots` | `None` | 精确计算。正整数表示有限次采样，序列表示分段。也可用 `@qml.set_shots(...)` 为某个 QNode 设置。 |
| `compute_device` | `"cpu"` | FQ 的计算硬件。CPU 保持原实现；`"cuda"` 或 `"cuda:0"` 选择 NVIDIA GPU，已在 RTX 4060 Laptop 上验证。 |
| `backend` | `"pytorch"` | FQ 的数值后端。已验证 PyTorch。它与 QNode 的 `interface` 是不同设置，后者决定用户怎样传参数和接收梯度。 |
| `mode` | `None` | 省略时，普通电路使用状态向量，遇到噪声通道或密度矩阵制备时使用 FQ 的精确密度矩阵模拟。显式指定 `"density_matrix"` 会让所有电路都返回混态形式的状态。显式指定 `"statevector"` 时，含混态操作的电路会报错。 |
| `precision` | `"complex128"` | FQ 接受 `complex64`、`complex128`。插件测试验证了单精度状态的类型，本文算法结果取自默认双精度。 |

**设备支持边界。** CPU 和 CUDA 均已验证状态向量和密度矩阵。两种实现的求导接口和限制见 [CUDA 指南](CUDA.md) 与下文 CPU 说明。[FQ 参数定义](../FlagQuantum/flagquantum/runtime/options.py) · [CPU 设备实现](src/pennylane_flagquantum/device.py)

### 密度矩阵输入与噪声

```python
import numpy as np
import pennylane as qml

dev = qml.device("flagquantum.qubit", wires=1)

@qml.qnode(dev)
def relax(rho):
    qml.QubitDensityMatrix(rho, wires=0)
    qml.AmplitudeDamping(0.25, wires=0)
    return qml.probs(wires=0), qml.state()

probs, final_rho = relax(np.diag([0.3, 0.7]))
print(probs)      # [0.475, 0.525]
print(final_rho)  # 对角元为 0.475 和 0.525 的 2 × 2 密度矩阵
```

`QubitDensityMatrix(rho, wires=...)` 按给定的线路顺序读取矩阵。对于 k 根线，输入须为形状 `(2**k, 2**k)`、迹为 1 的半正定厄米矩阵。也可以在电路中途替换部分比特的状态，其余比特保留替换前的约化态。

内置通道（如振幅阻尼、退相位、去极化）和自定义 `qml.QubitChannel` 均使用 PennyLane 给出的 Kraus 矩阵，按电路顺序交给 FQ 执行。`qml.NoiseModel` 与 `qml.noise.add_noise` 可以按门或按测量插入通道。精确执行时 `qml.state()` 在混态路径返回完整密度矩阵，`qml.density_matrix(wires)` 返回所选比特的约化态。有限 shots 支持样本、计数和分段采样。

固定噪声或固定输入密度矩阵时，可用 `diff_method="parameter-shift"` 对支持移位规则的门参数求导。混态路径不提供设备级 `backprop` 或 `adjoint`，也不对输入密度矩阵求导。密度矩阵本身需要存储 `4**n` 个元素，适用规模取决于比特数与内存。从插件目录运行 `python -m pytest -q tests/test_mixed.py` 可复测上述功能。[混态测试](tests/test_mixed.py)

### 求导和运行统计

`diff_method`、`interface` 和 `mcm_method` 是 QNode 参数。三种求导路径虽然共用电路预处理，得到梯度的方式不同。

| `diff_method` | shots 与适用条件 | 梯度怎样得到 |
|---|---|---|
| `"parameter-shift"` | 精确或有限 shots，门参数与测量需要适用的移位规则 | PennyLane 生成参数偏移后的线路，由插件分别交给 FQ 前向执行，再由 PennyLane 组合结果。有限 shots 的梯度有采样误差。 |
| `"backprop"` | CPU + PyTorch + statevector，Torch、Autograd 或 JAX 接口，`shots=None`，解析状态测量；排除 `SparseHamiltonian` | 三种接口的前向态均由 `fq.Circuit.state()` 计算。Torch 直接保留计算图；Autograd 和 JAX 分别通过 VJP、JVP 对相同顺序的局部门矩阵乘积求导，支持二阶导数。 |
| `"adjoint"` | 相同的 CPU 后端，`shots=None`，一阶导数，固定可观测量的期望值；可训练门分解后须满足生成元等条件 | FQ 前向计算最终状态，PennyLane 的 `adjoint_jacobian()` 从这个状态反向扫描。联合请求数值和梯度时复用同一次前向结果。不支持可训练初态或可训练可观测量。 |

`diff_method="best"` 由 PennyLane 和设备共同选择。在满足条件的 Torch 精确线路上，插件选择 backprop。运行统计可通过 `with qml.Tracker(dev) as tracker:` 读取，执行后查看 `tracker.totals` 或 `tracker.history`。插件使用 PennyLane 的 `simulator_tracking`，按执行路径记录批次、模拟次数、执行数、shots、资源或求导计数；这些计数按 PennyLane 的设备统计规则定义。[Tracker 实现](../pennylane/pennylane/devices/modifiers/simulator_tracking.py)

## 4. 可以运行哪些门和算法

FQ 直接识别的基本门包括 `Identity`、`X/Y/Z`、`Hadamard`、`S`、`T`、`SX`、`RX/RY/RZ`、`PhaseShift`、`CNOT/CY/CZ`、`SWAP`、`CRX/CRY/CRZ`、`ControlledPhaseShift`、`IsingXX/YY/ZZ`、`Toffoli` 和 `CSWAP`。插件另行保留 `GlobalPhase`，以便 `state()` 返回正确的复振幅。

对于高层模板，PennyLane 先分解操作，能落到这些基本门的电路就可以继续执行。在已验证的 CPU 后端，`QubitUnitary`、`BlockEncode`、`DoubleExcitationPlus`、`DoubleExcitationMinus` 及其部分受控、幂、伴随形式还可以直接转成 FQ 的 `any` 矩阵指令，条件是有矩阵且**整个操作最多作用在 4 根线上**。这个上限只约束单个直接矩阵指令。下面的量子蒙特卡洛算例就使用了 6 个比特。

| 算法或模板 | 实际验证的内容 |
|---|---|
| 量子傅里叶变换与相位估计 | `QFT`、`AQFT`、`QuantumPhaseEstimation`。相位估计算例读取 3 个估计比特的概率，得到相位 0.125。 |
| Grover 搜索 | 3 比特线路执行两轮 oracle 和 `GroverOperator`，精确模式下目标串 `111` 的概率为 0.9453125。 |
| 量子奇异值变换（QSVT） | 2 比特算例将矩阵 `[[0.1]]` 交给 `BlockEncode`，配合三个 `PCPhase` 执行 `QSVT`。精确的 Z 期望值约为 0.93709536。 |
| 量子蒙特卡洛 | `QuantumMonteCarlo` 使用 3 个目标比特和 3 个估计比特，对离散分布上的函数编码。由估计寄存器的概率峰解码，算例结果约为 0.30865828。 |
| 时间演化 | `ApproxTimeEvolution`、`CommutingEvolution`、`TrotterProduct`、`QDrift` 的上游电路实例。 |
| 变分电路和编码 | `QAOAEmbedding`、`StronglyEntanglingLayers`、`BasicEntanglerLayers`、`AmplitudeEmbedding`、`AngleEmbedding` 等。这里验证了线路输出；优化器、训练轮数和收敛性由用户的经典程序决定。 |
| 量子化学和张量网络形式的线路 | `UCCSD`、`GateFabric`、`ParticleConservingU1/U2`、`kUpCCGSD`，以及 `MPS`、`TTN`、`MERA` 线路模板。它们在此均由状态向量后端执行。 |

**测试记录。** 在 CPU + PyTorch 下，插件自身的 55 项回归测试全部通过，其中 24 项验证混态功能。PennyLane 官方通用设备套件每轮收集 408 项。精确模式下 373 通过、35 跳过，10,000 次采样下 346 通过、62 跳过。此前跳过的 `QubitDensityMatrix` 用例在两轮均通过。[官方套件与运行方法](tests/pennylane_device/README.md) · [插件基础测试](tests/test_device.py) · [跨接口梯度、矩阵门和自定义测量回归](tests/test_device_extensions.py) · [混态测试](tests/test_mixed.py)

## 5. 引入通用设备套件之前的七次 Git 存档

下表按时间从早到晚排列。包元数据中的版本一直为 `0.1.0`，查看具体实现时请使用提交编号。

| 提交 | 这次存档已有的功能 |
|---|---|
| `de3e63c` | 首个存档。注册设备，接通单条和批量 tape、比特映射、FQ 门转换、精确测量、有限 shots 分组和分段采样；已有参数移位和广播的基础测试。 |
| `19a6281` | 把广播展开和递归门分解接入预处理，覆盖态制备、模板和采样基变换用到的门，并保留全局相位。 |
| `623a913` | 在 CPU 状态向量后端增加小型矩阵门路径，保留受控、幂和伴随操作的完整矩阵及线路顺序。 |
| `5311714` | 引入 PennyLane 的 `simulator_tracking`，让 `qml.Tracker` 获取设备统计。 |
| `4c6714d` | 增加 Torch 精确 backprop，保留计算图，并增加与参考设备梯度对照、有限 shots 拒绝 backprop 的测试。 |
| `b4c2a53` | 增加 adjoint 的能力检查、单独求导和联合求值求导接口。测试覆盖雅可比、前向状态复用及不适用的测量。 |
| `037ab14` | 增加中途测量、条件门、重置与辅助线路管理。验证测量后的比特复用、逐次样本关联、全部用户线路的输出和条件旋转的三种梯度。 |

在本插件目录执行 `git log --oneline --reverse -- .` 可重看这段历史。用 `git show 037ab14 -- .` 可以查看某次存档的实际差异。

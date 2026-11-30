# PennyLane–FlagQuantum 测试范围清单

本文作为后续扩展 PennyLane 官方测试并以 FQ 为被测设备的工作清单。纳入标准是：测试行为会把量子线路、测量或求导请求交给 PennyLane 设备执行。是否已知 FQ 支持该功能，不影响是否纳入；失败应记录为兼容性缺口或测试适配问题，不能因为当前实现不支持而从范围中删掉。

**2026-11-25 更新：** 已将下述补充范围的静态候选拆成 FQ CPU 副本和暂缓副本。后文“后续”表格保留最初的范围定义；以[逐文件实测记录和复测命令](PENNYLANE_CPU_RESULTS.md)为准。此批次独立于之前的 12 个通用设备模块和插件回归。

## 当前已验证

插件自己的测试：

- `tests/test_device.py`
- `tests/test_device_extensions.py`

从 PennyLane 官方外部设备共用套件复制的 12 个模块：

- `tests/pennylane_device/test_compare_default_qubit.py`
- `tests/pennylane_device/test_gates.py`
- `tests/pennylane_device/test_gates_with_expval.py`
- `tests/pennylane_device/test_gradients_autograd.py`
- `tests/pennylane_device/test_gradients_jax.py`
- `tests/pennylane_device/test_gradients_torch.py`
- `tests/pennylane_device/test_measurements.py`
- `tests/pennylane_device/test_properties.py`
- `tests/pennylane_device/test_return_system.py`
- `tests/pennylane_device/test_templates.py`
- `tests/pennylane_device/test_tracker.py`
- `tests/pennylane_device/test_wires.py`

这 12 个模块来自当前 PennyLane 检出版本 `bdcd5279e2936dbae1275d208147cc5e30153b12` 的 `pennylane/devices/tests/`。上游套件的设备 fixture 指向 `flagquantum.qubit`；显式写出的 `default.qubit` 是对照设备，不能替换。

已记录的本地基线（2026-11-25）：插件回归 31 通过、0 跳过、0 失败；官方套件精确模式 372 通过、36 跳过、0 失败；`shots=10000` 模式 345 通过、63 跳过、0 失败。跳过项不算通过。

## 后续要纳入的设备集成测试

下面的表格记录最初按功能划分的上游来源范围。本次已按[逐文件报告](PENNYLANE_CPU_RESULTS.md)拆入 CPU 和暂缓目录；一个文件进入插件不代表其中所有断言或参数组合都已运行。参考设备仍可用于期望值对照。

| 测试主题 | 上游文件范围 | 纳入原因 |
|---|---|---|
| 梯度和微分接口 | `pennylane/tests/gradients/core/test_adjoint_diff.py`、`test_adjoint_metric_tensor.py`、`test_fisher.py`、`test_gradient_transform.py`、`test_hadamard_gradient.py`、`test_jvp.py`、`test_metric_tensor.py`、`test_vjp.py`；`gradients/finite_diff/test_finite_difference.py`、`test_finite_difference_shot_vec.py`、`test_spsa_gradient.py`、`test_spsa_gradient_shot_vec.py`；`gradients/parameter_shift/test_parameter_shift.py`、`test_parameter_shift_hessian.py`、`test_parameter_shift_shot_vec.py` | 验证 QNode 经设备执行时的反向/前向导数、参数移位、有限差分、Hessian、向量积和 shot vector；只取实际通过设备执行的集成用例。 |
| 测量和返回值 | `pennylane/tests/measurements/test_*.py`（12 个模块）；`pennylane/tests/test_return_types_qnode.py`、`pennylane/tests/test_tensor_measurements.py` | 覆盖期望值、方差、概率、态、采样、计数、熵、互信息、经典影子及 QNode 返回结构；只计被 FQ 执行的用例。 |
| 噪声信道及缓解 | `pennylane/tests/noise/test_add_noise.py`、`test_conditionals.py`、`test_insert_ops.py`、`test_mitigate.py`、`test_noise_model.py`；`pennylane/tests/ops/test_channel_ops.py` | 验证噪声变换/模型生成的线路是否交给 FQ 执行，以及执行结果和梯度；纯噪声模型数据结构单测不算 FQ 执行测试。 |
| 门、可观测量和状态制备 | `pennylane/tests/ops/**/test_*.py` 中实际构造 QNode、调用设备或执行变换后线路的用例（63 个模块的目录全集中筛选）；重点包含 `ops/test_mid_measure.py`、`ops/test_pauli_measure.py`、`ops/qubit/test_arithmetic_ops.py`、`test_matrix_ops.py`、`test_non_parametric_ops.py`、`test_observables.py`、`test_parametric_ops.py`、`test_qchem_ops.py`、`test_sparse.py`、`test_special_unitary.py`、`test_state_prep.py` | 扩展官方门测试，覆盖运算符在真实 QNode 执行中的映射、分解、可观测量组合和态制备。算符矩阵/本征值等只测 PennyLane 数学定义的断言不计入。 |
| PennyLane 模板 | `pennylane/tests/templates/**/test_*.py`（87 个模块） | 模板是用户常用的电路构造层；对执行型用例把设备改为 FQ，可验证模板分解后是否能在 FQ 上运行。模板矩阵、参数形状等纯单元断言不算设备测试。 |
| 线路变换 | `pennylane/tests/transforms/**/test_*.py`（46 个模块中实际执行变换后线路的用例） | 验证批处理、广播、测量对角化、非对易测量拆分、延迟测量、转译和优化线路能否交由 FQ 执行。只测试变换输出 tape 的数学/结构断言不计入。 |
| QNode、shots 和接口工作流 | `pennylane/tests/workflow/interfaces/**/test_*.py`（20 个模块）；`pennylane/tests/workflow/test_qnode.py`、`test_qnode_legacy.py`、`test_construct_batch.py`、`test_resolve_diff_method.py`、`test_resolve_execution_config.py`、`test_resolve_mcm_config.py`、`test_setup_transform_program.py` 中直接运行被测设备的用例 | 验证 Autograd、JAX、Torch、JIT、批量执行、有限 shots、shot vector、QNode 变换和求导配置在设备边界上的行为。框架只检查 mock 或临时设备的测试不计入。 |
| 动态线路和中途测量 | `pennylane/tests/control_flow/test_for_loop.py`、`test_while_loop.py`；`pennylane/tests/transforms/test_defer_measurements.py`、`test_dynamic_one_shot.py`；以及 `ops/test_mid_measure.py` 的设备执行用例 | 验证循环/条件线路、中途测量及其变换后的执行路径。测试只构造 PL 控制流表示而没有调用 FQ 时不算通过。 |
| 捕获 / 程序表示 | `pennylane/tests/capture/**/test_*.py`（36 个模块中直接用设备执行捕获线路的用例） | 作为高级工作流补充，验证捕获后的 QNode/线路能否到达设备；只测 tracer、primitive 或解释器内部行为的断言排除。 |
| 经典影子 | `pennylane/tests/shadow/test_shadow_class.py`、`test_shadow_entropies.py`、`test_shadow_transforms.py` 中实际由 QNode 设备执行的用例 | 检验经典影子测量和相关变换从 PennyLane 工作流到设备的端到端路径。 |
| 应用级 QNode | `pennylane/tests/test_vqe.py`、`pennylane/tests/optimize/**/test_*.py`（19 个模块中以 QNode 执行目标函数的用例） | 验证设备接入常用优化器/VQE 工作流；它们属于应用集成补充，不代替设备契约测试。 |

### 专项环境扩展

以下属于更具体的 PennyLane 工作流，应单独成批登记运行环境和结果：

- GPU 接口：`pennylane/tests/gpu/test_gpu_torch.py`。只有实际在 FQ GPU 执行配置上运行才算 GPU 验证。
- FTQC：`pennylane/tests/ftqc/**/test_*.py` 中把 FTQC 电路交给设备执行的用例。纯 FTQC 算子/图结构测试不算设备测试。
- 量子化学：`pennylane/tests/qchem/**/test_*.py` 中生成并执行 QNode 的用例。积分、哈密顿量构造等经典侧单测不算 FQ 测试。

## 明确不作为 FQ 设备测试的内容

- `pennylane/tests/devices/default_qubit/**`、`default_tensor/**`、`qubit/**`、`qubit_mixed/**`：这些测试 PennyLane 内置模拟器的状态向量/密度矩阵算法、采样器、内部状态和私有方法。即使文件里调用 QNode，也不能把其通过记为 FQ 通过。
- `pennylane/tests/devices/test_device_api.py`、`test_preprocess.py`、`test_execution_config.py` 等以临时 `Device` 子类、mock 或内部 API 为断言对象的测试：验证 PennyLane 框架/设备基类自身，不验证插件实例。
- 只验证 PennyLane 算符矩阵、数学公式、变换产生的 tape 结构、模板参数或绘图结果，且没有把线路交给 FQ 执行的测试。
- 通过其他设备（例如 Lightning、第三方硬件插件）专有 API、GPU 硬件或专有返回值的测试，不能直接改名为 FQ 测试；若要覆盖同一用户功能，需要用 FQ 建立对应的集成用例。

## 文件数和筛选口径

当前 PennyLane checkout 的提交为 `bdcd5279e2936dbae1275d208147cc5e30153b12`。该版本有 632 个上游测试文件。按当时的 AST 规则，353 个文件调用名字末段为 `qnode`、`QNode` 或 `execute` 的函数；其中 38 个位于 `pennylane/devices/tests/` 或 `tests/devices/`（路径相对上游仓库根目录）。实际剩余 **315 个候选**。此前报为 304，误把目录中未命中 AST 的文件也扣除了。这是静态候选数，不是 FQ 通过数，也不包括完全依靠外部 fixture 执行而未命中该规则的模块。

筛选必须看测试断言的执行对象，而不是仅看字符串是否包含 `QNode`、`execute` 或 `device`：只有被测线路最终由 FQ 实例执行的用例才计入 FQ 覆盖。上表按功能给出后续移植的来源模块；涉及大型目录时应只移植其中执行型用例，不要整目录复制后把内部单测误记成设备结果。

## 运行和记录规则

从插件根目录运行当前基线：

```sh
python -m pytest -q tests/test_device.py tests/test_device_extensions.py
python -m pytest -q tests/pennylane_device
python -m pytest -q tests/pennylane_device --shots=10000
```

补充模块移植后也必须作为 FQ 设备测试批次单独运行。每批记录 PennyLane/FQ/依赖版本、设备 fixture、后端、shots、精度、命令及通过/失败/跳过数；每个跳过都登记理由。参考设备只可用于对照结果。通过该清单只能说明列出的集成用例已验证，不能推断 PennyLane 全部 632 个测试或所有 PennyLane 功能均已由 FQ 实现。

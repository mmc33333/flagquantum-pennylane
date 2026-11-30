# PennyLane 候选文件：FQ CPU 实测

**2026-11-26 至 27 日修复记录。** [修改前的插件快照](../../output/pennylane-flagquantum-pre-device-fixes-2026-11-26.zip)，SHA-256 `f5dac2fa294af5459fbac0d214834dbdc38af198089e93b67738f70ce33daabe`。未运行 GPU 测试。最终收集到 15,962 个移植 CPU 用例 ID；实际结果按参数 ID 合并各轮日志，见[逐用例清单](../../output/fq-cpu-device-2026-11-26/cpu-ledger.jsonl)。这不是在最终源码上从头单次运行得到的计数。纯配置断言、依赖缺失、需要其他执行设备等跳过原因分别保存在清单里。

| CPU 范围 | 此轮已记录的结果 | 原始日志（相对插件根目录） |
|---|---|---|
| 历史记录中的 701 个 ID 与插件自测 | 636 passed；115 skipped；5 xfailed | `../output/fq-cpu-device-2026-11-26/historical-final.log` |
| 插件三个自测文件、通用设备套件，以及采样、计数、概率和受控门 | 657 passed；46 skipped；20 xfailed | `../output/fq-cpu-device-2026-11-26/cpu-contract.log` |
| 完整移植 CPU 参数矩阵首轮 | 旧进程在 43% 处因 JAX/XLA 编译器 abort 终止；7053 条已落盘的阶段记录中有 192 条失败。此列不是当前版本的最终失败数 | `../output/fq-cpu-device-2026-11-26/cpu-all.log` |
| 插件自测和先前失败的门、模板、JAX JIT 等用例 | 94 passed；原先会退出进程的 JAX 酉矩阵分解已在开启 JIT 的情况下通过 | `../output/fq-cpu-device-2026-11-26/rechecked-cpu.log` |
| JAX 采样后选择、四阶有限差分和反射梯度 | 7 passed | `../output/fq-cpu-device-2026-11-26/postselect-statistics-r2.log` |
| 在最终源码上独立运行全部插件自测和通用设备测试 | 428 passed，35 skipped，0 failed | [最终设备测试日志](../../output/fq-cpu-device-2026-11-26/final-device-contract.log) |
| 完整移植 CPU 参数矩阵的逐用例审计 | 15,962 个 ID：11,563 passed，3,981 skipped，405 xfailed，13 xpassed，0 failed，0 缺记录。按修复批次合并，同一 ID 取后续复测结果。WSL 重启打断了从头复跑最终版的尝试。最后 70 项在插件工作目录以当前源码串行补测，67 项通过，3 项在校验输入异常后因没有完成设备执行而记为跳过 | [逐用例结果](../../output/fq-cpu-device-2026-11-26/cpu-ledger.jsonl) · [最终源码校验值](../../output/fq-cpu-device-2026-11-26/final-manifest.json) · [最终补测批次](../../output/fq-cpu-device-2026-11-26/final-chunk-progress.txt) |

跳过不等同于通过。其中 1,804 项只检查配置、构造或错误语义，没有一次成功的设备结果；1,341 项明确需要另一种模拟器；其余跳过依上游 fixture，包括参数方法、shots、接口和可选依赖条件。13 项 xpassed 是上游标记为预期失败、但本轮断言实际通过的测试。对设备执行后发生的错误仍保留并检查错误语义。每项记录含阶段、结果以及边界审计信息。

复测完整移植范围：在插件根目录执行 `bash tests/run_fq_cpu.sh tests/pennylane_cpu -m "not gpu" -q`。无参数运行脚本是逐文件抽样。环境较小时，按目录或用例 ID 分进程，慢速模板需要超过 120 秒。三个插件自测文件和 `tests/pennylane_device` 是另外的测试范围；以下批次存在重叠，不合计。

只检查默认设备私有实现、日志条数或 JAX 内部计算图形式的断言不能用来判断 FQ 数值是否正确；移植副本保留独立的数值、形状、类型或错误语义检查。跳过、预期失败和中断均不计作通过。

## 2026-11-25 原始基线（下表保留当时的数据）

315 个来源文件逐一登记。211 个仅有 CPU 副本，73 个拆成 CPU 和暂缓两份，31 个只有暂缓副本。
两批合计 701 个不同的 pytest 用例 ID；186 个来源文件至少有一项断言通过并由 FQ 成功返回。按 ID 去重：{'skipped': 112, 'passed': 548, 'failed': 36, 'xfailed': 5}。导入时跳过的模块没有用例 ID，另见表格。

- 逐文件抽样（每个可收集模块最多 1 项）：`29 failed, 184 passed, 68 skipped, 15682 deselected, 3 xfailed, 7 warnings in 375.38s (0:06:15)`
- 重点批次（CPU 副本中的嵌入模板、噪声、状态测量、sign_expand）：`7 failed, 372 passed, 50 skipped, 2 xfailed, 31 warnings in 177.07s (0:02:57)`
- 没有运行暂缓目录。完整 CPU 参数矩阵尚未全跑。失败包括设备构造、预处理和执行阶段，也可能是上游对默认实现的假设；不能一概解释为 FQ 算错。
- 设备边界检查：只有 FlagQuantumDevice 的 execute / compute_derivatives / execute_and_compute_derivatives 至少一次成功返回，且用例自身通过，才计通过。构造 QNode、静态线路或异常断言没有成功返回时记跳过。这是设备接口覆盖，不保证每个梯度分支都调用底层 fq.run。
- 环境：WSL Debian，Python 3.12.16，PennyLane 0.46.0-dev160（bdcd5279e2936dbae1275d208147cc5e30153b12），FlagQuantum 0.4.0，PyTorch 2.14.1+cpu，CPU / complex128。JAX_ENABLE_X64=1，shots 随上游参数。抽样单项限时 90 秒，重点批次 120 秒。

从插件根目录运行（使用上述版本并安装项目的 upstream-tests 可选依赖，启用各接口所需包）：

```sh
python -m pytest tests/pennylane_cpu --fq-per-file=1 --timeout=90 -q -rs
python -m pytest tests/pennylane_cpu/templates/embeddings tests/pennylane_cpu/noise tests/pennylane_cpu/measurements/test_state.py tests/pennylane_cpu/transforms/test_sign_expand.py --timeout=120 -q -rs
python -m pytest tests/pennylane_cpu -q -rs  # 所有 CPU 参数组合（耗时）
```

[逐用例结果、跳过和失败原因](fq_results/cases.json) · [静态筛选清单](pennylane_candidates.json) · [暂缓目录说明](pennylane_deferred/README.md)

| 上游来源（相对 PennyLane 仓库） | 插件副本 | 本轮去重结果 |
|---|---|---|
| `pennylane/labs/tests/estimator_beta/test_estimate.py` | [CPU](pennylane_cpu/labs/estimator_beta/test_estimate.py) | 1 跳过 |
| `pennylane/labs/tests/profiler/test_profiler.py` | [CPU](pennylane_cpu/labs/profiler/test_profiler.py) | 1 跳过 |
| `pennylane/labs/tests/tcdq/test_iqp_expval.py` | [CPU](pennylane_cpu/labs/tcdq/test_iqp_expval.py) | 1 通过 |
| `pennylane/labs/tests/tcdq/test_mmd_loss_pauli.py` | [CPU](pennylane_cpu/labs/tcdq/test_mmd_loss_pauli.py) | 1 通过 |
| `pennylane/labs/tests/tcdq/test_qudit_expval.py` | [CPU](pennylane_cpu/labs/tcdq/test_qudit_expval.py) | 1 通过 |
| `pennylane/labs/tests/transforms/test_select_pauli_rot_phase_gradient_transform.py` | [CPU](pennylane_cpu/labs/transforms/test_select_pauli_rot_phase_gradient_transform.py) | 1 通过 |
| `tests/backline/test_device.py` | [暂缓](pennylane_deferred/backline/test_device.py) | 暂缓，未运行 |
| `tests/capture/autograph/test_autograph.py` | [CPU](pennylane_cpu/capture/autograph/test_autograph.py) | 1 跳过 |
| `tests/capture/autograph/test_autograph_for_loop.py` | [CPU](pennylane_cpu/capture/autograph/test_autograph_for_loop.py) | 1 跳过 |
| `tests/capture/autograph/test_autograph_item_assignment.py` | [CPU](pennylane_cpu/capture/autograph/test_autograph_item_assignment.py) | 1 跳过 |
| `tests/capture/autograph/test_autograph_logical_ops.py` | [CPU](pennylane_cpu/capture/autograph/test_autograph_logical_ops.py) | 1 跳过 |
| `tests/capture/autograph/test_autograph_while_loop.py` | [CPU](pennylane_cpu/capture/autograph/test_autograph_while_loop.py) | 1 跳过 |
| `tests/capture/autograph/test_if_else.py` | [CPU](pennylane_cpu/capture/autograph/test_if_else.py) | 1 跳过 |
| `tests/capture/gradients/test_capture_diff.py` | [CPU](pennylane_cpu/capture/gradients/test_capture_diff.py) | 1 跳过 |
| `tests/capture/test_base_interpreter.py` | [CPU](pennylane_cpu/capture/test_base_interpreter.py) | 1 跳过 |
| `tests/capture/test_capture_cond.py` | [CPU](pennylane_cpu/capture/test_capture_cond.py) | 1 跳过 |
| `tests/capture/test_capture_for_loop.py` | [CPU](pennylane_cpu/capture/test_capture_for_loop.py) | 1 跳过 |
| `tests/capture/test_capture_mid_measure.py` | [CPU](pennylane_cpu/capture/test_capture_mid_measure.py) | 1 跳过 |
| `tests/capture/test_capture_pauli_measure.py` | [CPU](pennylane_cpu/capture/test_capture_pauli_measure.py) | 1 跳过 |
| `tests/capture/test_capture_qnode.py` | [CPU](pennylane_cpu/capture/test_capture_qnode.py) / [暂缓](pennylane_deferred/capture/test_capture_qnode.py) | 1 跳过 |
| `tests/capture/test_capture_transforms.py` | [CPU](pennylane_cpu/capture/test_capture_transforms.py) / [暂缓](pennylane_deferred/capture/test_capture_transforms.py) | 1 跳过 |
| `tests/capture/test_capture_while_loop.py` | [CPU](pennylane_cpu/capture/test_capture_while_loop.py) | 1 跳过 |
| `tests/capture/test_make_plxpr.py` | [CPU](pennylane_cpu/capture/test_make_plxpr.py) | 1 跳过 |
| `tests/capture/test_measurements_capture.py` | [CPU](pennylane_cpu/capture/test_measurements_capture.py) | 1 跳过 |
| `tests/capture/test_nested_plxpr.py` | [CPU](pennylane_cpu/capture/test_nested_plxpr.py) | 1 跳过 |
| `tests/circuit_graph/test_circuit_graph.py` | [CPU](pennylane_cpu/circuit_graph/test_circuit_graph.py) | 1 跳过 |
| `tests/circuit_graph/test_circuit_graph_hash.py` | [CPU](pennylane_cpu/circuit_graph/test_circuit_graph_hash.py) | 1 跳过 |
| `tests/control_flow/test_for_loop.py` | [暂缓](pennylane_deferred/control_flow/test_for_loop.py) | 暂缓，未运行 |
| `tests/control_flow/test_while_loop.py` | [暂缓](pennylane_deferred/control_flow/test_while_loop.py) | 暂缓，未运行 |
| `tests/core/operator/test_core_operator.py` | [CPU](pennylane_cpu/core/operator/test_core_operator.py) | 1 通过 |
| `tests/core/test_compile_pipeline.py` | [CPU](pennylane_cpu/core/test_compile_pipeline.py) | 1 通过 |
| `tests/core/test_cotransform_cache.py` | [CPU](pennylane_cpu/core/test_cotransform_cache.py) | 1 跳过 |
| `tests/core/test_measurements.py` | [CPU](pennylane_cpu/core/test_measurements.py) | 1 通过 |
| `tests/core/test_transform.py` | [CPU](pennylane_cpu/core/test_transform.py) / [暂缓](pennylane_deferred/core/test_transform.py) | 1 通过 |
| `tests/debugging/test_PLDB.py` | [CPU](pennylane_cpu/debugging/test_PLDB.py) | 1 失败 |
| `tests/debugging/test_debugger.py` | [CPU](pennylane_cpu/debugging/test_debugger.py) | 1 通过 |
| `tests/debugging/test_snapshots.py` | [CPU](pennylane_cpu/debugging/test_snapshots.py) / [暂缓](pennylane_deferred/debugging/test_snapshots.py) | 1 通过 |
| `tests/decomposition/test_symbolic_decomposition.py` | [暂缓](pennylane_deferred/decomposition/test_symbolic_decomposition.py) | 暂缓，未运行 |
| `tests/docs/test_supported_confs.py` | [CPU](pennylane_cpu/docs/test_supported_confs.py) | 1 通过 |
| `tests/drawer/test_draw.py` | [CPU](pennylane_cpu/drawer/test_draw.py) / [暂缓](pennylane_deferred/drawer/test_draw.py) | 1 跳过 |
| `tests/drawer/test_draw_catalyst.py` | [暂缓](pennylane_deferred/drawer/test_draw_catalyst.py) | 暂缓，未运行 |
| `tests/drawer/test_draw_mpl.py` | [CPU](pennylane_cpu/drawer/test_draw_mpl.py) | could not import 'matplotlib': No module named 'matplotlib' |
| `tests/drawer/test_label.py` | [CPU](pennylane_cpu/drawer/test_label.py) | 1 跳过 |
| `tests/estimator/templates/test_estimator_subroutines.py` | [CPU](pennylane_cpu/estimator/templates/test_estimator_subroutines.py) / [暂缓](pennylane_deferred/estimator/templates/test_estimator_subroutines.py) | 1 跳过 |
| `tests/estimator/test_estimator_estimate.py` | [CPU](pennylane_cpu/estimator/test_estimator_estimate.py) | 1 跳过 |
| `tests/ftqc/test_cond_measure.py` | [CPU](pennylane_cpu/ftqc/test_cond_measure.py) | 1 预期失败 |
| `tests/ftqc/test_decomposition.py` | [CPU](pennylane_cpu/ftqc/test_decomposition.py) / [暂缓](pennylane_deferred/ftqc/test_decomposition.py) | 1 通过 |
| `tests/ftqc/test_ftqc_graph_state_prep.py` | [CPU](pennylane_cpu/ftqc/test_ftqc_graph_state_prep.py) | 1 通过 |
| `tests/ftqc/test_mbqc_gates.py` | [CPU](pennylane_cpu/ftqc/test_mbqc_gates.py) | 1 预期失败 |
| `tests/ftqc/test_operations.py` | [CPU](pennylane_cpu/ftqc/test_operations.py) | 1 通过 |
| `tests/ftqc/test_parametric_mid_measure.py` | [CPU](pennylane_cpu/ftqc/test_parametric_mid_measure.py) | 1 预期失败 |
| `tests/ftqc/test_qubit_graph.py` | [CPU](pennylane_cpu/ftqc/test_qubit_graph.py) | 1 通过 |
| `tests/gpu/test_gpu_torch.py` | [暂缓](pennylane_deferred/gpu/test_gpu_torch.py) | 暂缓，未运行 |
| `tests/gradients/core/test_adjoint_diff.py` | [暂缓](pennylane_deferred/gradients/core/test_adjoint_diff.py) | 暂缓，未运行 |
| `tests/gradients/core/test_adjoint_metric_tensor.py` | [CPU](pennylane_cpu/gradients/core/test_adjoint_metric_tensor.py) | 1 通过 |
| `tests/gradients/core/test_fisher.py` | [CPU](pennylane_cpu/gradients/core/test_fisher.py) / [暂缓](pennylane_deferred/gradients/core/test_fisher.py) | 1 通过 |
| `tests/gradients/core/test_gradient_transform.py` | [CPU](pennylane_cpu/gradients/core/test_gradient_transform.py) | 1 通过 |
| `tests/gradients/core/test_hadamard_gradient.py` | [CPU](pennylane_cpu/gradients/core/test_hadamard_gradient.py) | 1 通过 |
| `tests/gradients/core/test_jvp.py` | [CPU](pennylane_cpu/gradients/core/test_jvp.py) | 1 通过 |
| `tests/gradients/core/test_metric_tensor.py` | [CPU](pennylane_cpu/gradients/core/test_metric_tensor.py) / [暂缓](pennylane_deferred/gradients/core/test_metric_tensor.py) | 1 通过 |
| `tests/gradients/core/test_vjp.py` | [CPU](pennylane_cpu/gradients/core/test_vjp.py) | 1 通过 |
| `tests/gradients/finite_diff/test_finite_difference.py` | [CPU](pennylane_cpu/gradients/finite_diff/test_finite_difference.py) / [暂缓](pennylane_deferred/gradients/finite_diff/test_finite_difference.py) | 1 通过 |
| `tests/gradients/finite_diff/test_finite_difference_shot_vec.py` | [CPU](pennylane_cpu/gradients/finite_diff/test_finite_difference_shot_vec.py) / [暂缓](pennylane_deferred/gradients/finite_diff/test_finite_difference_shot_vec.py) | 1 失败 |
| `tests/gradients/finite_diff/test_spsa_gradient.py` | [CPU](pennylane_cpu/gradients/finite_diff/test_spsa_gradient.py) / [暂缓](pennylane_deferred/gradients/finite_diff/test_spsa_gradient.py) | 1 通过 |
| `tests/gradients/finite_diff/test_spsa_gradient_shot_vec.py` | [CPU](pennylane_cpu/gradients/finite_diff/test_spsa_gradient_shot_vec.py) / [暂缓](pennylane_deferred/gradients/finite_diff/test_spsa_gradient_shot_vec.py) | 1 失败 |
| `tests/gradients/parameter_shift/test_parameter_shift.py` | [CPU](pennylane_cpu/gradients/parameter_shift/test_parameter_shift.py) / [暂缓](pennylane_deferred/gradients/parameter_shift/test_parameter_shift.py) | 1 通过 |
| `tests/gradients/parameter_shift/test_parameter_shift_hessian.py` | [CPU](pennylane_cpu/gradients/parameter_shift/test_parameter_shift_hessian.py) | 1 通过 |
| `tests/gradients/parameter_shift/test_parameter_shift_shot_vec.py` | [CPU](pennylane_cpu/gradients/parameter_shift/test_parameter_shift_shot_vec.py) / [暂缓](pennylane_deferred/gradients/parameter_shift/test_parameter_shift_shot_vec.py) | 1 通过 |
| `tests/io/qasm_interpreter/test_interpreter.py` | [CPU](pennylane_cpu/io/qasm_interpreter/test_interpreter.py) | could not import 'openqasm3': No module named 'openqasm3' |
| `tests/io/test_io.py` | [CPU](pennylane_cpu/io/test_io.py) | 1 跳过 |
| `tests/io/test_qasm.py` | [CPU](pennylane_cpu/io/test_qasm.py) / [暂缓](pennylane_deferred/io/test_qasm.py) | 1 跳过 |
| `tests/logging/test_logging_autograd.py` | [CPU](pennylane_cpu/logging/test_logging_autograd.py) | 1 失败 |
| `tests/math/test_functions.py` | [CPU](pennylane_cpu/math/test_functions.py) | 1 通过 |
| `tests/math/test_iqp_expval.py` | [CPU](pennylane_cpu/math/test_iqp_expval.py) | 1 通过 |
| `tests/math/test_is_independent.py` | [CPU](pennylane_cpu/math/test_is_independent.py) | 1 通过 |
| `tests/measurements/test_classical_shadow.py` | [CPU](pennylane_cpu/measurements/test_classical_shadow.py) / [暂缓](pennylane_deferred/measurements/test_classical_shadow.py) | 1 失败 |
| `tests/measurements/test_counts.py` | [CPU](pennylane_cpu/measurements/test_counts.py) | 1 失败 |
| `tests/measurements/test_expval.py` | [CPU](pennylane_cpu/measurements/test_expval.py) / [暂缓](pennylane_deferred/measurements/test_expval.py) | 1 失败 |
| `tests/measurements/test_measurements_legacy.py` | [暂缓](pennylane_deferred/measurements/test_measurements_legacy.py) | 暂缓，未运行 |
| `tests/measurements/test_mutual_info.py` | [CPU](pennylane_cpu/measurements/test_mutual_info.py) | 1 通过 |
| `tests/measurements/test_null_measurement.py` | [CPU](pennylane_cpu/measurements/test_null_measurement.py) | 1 通过 |
| `tests/measurements/test_probs.py` | [CPU](pennylane_cpu/measurements/test_probs.py) | 1 通过 |
| `tests/measurements/test_purity_measurement.py` | [CPU](pennylane_cpu/measurements/test_purity_measurement.py) | 1 通过 |
| `tests/measurements/test_sample.py` | [CPU](pennylane_cpu/measurements/test_sample.py) | 1 通过 |
| `tests/measurements/test_state.py` | [CPU](pennylane_cpu/measurements/test_state.py) / [暂缓](pennylane_deferred/measurements/test_state.py) | 77 通过，2 失败，3 跳过 |
| `tests/measurements/test_var.py` | [CPU](pennylane_cpu/measurements/test_var.py) | 1 通过 |
| `tests/measurements/test_vn_entropy.py` | [CPU](pennylane_cpu/measurements/test_vn_entropy.py) | 1 通过 |
| `tests/noise/test_add_noise.py` | [CPU](pennylane_cpu/noise/test_add_noise.py) / [暂缓](pennylane_deferred/noise/test_add_noise.py) | 6 通过，5 跳过，2 预期失败 |
| `tests/noise/test_insert_ops.py` | [CPU](pennylane_cpu/noise/test_insert_ops.py) | 5 通过 |
| `tests/noise/test_mitigate.py` | [CPU](pennylane_cpu/noise/test_mitigate.py) / [暂缓](pennylane_deferred/noise/test_mitigate.py) | 1 通过，5 跳过 |
| `tests/numpy/test_numpy_wrapper.py` | [CPU](pennylane_cpu/numpy/test_numpy_wrapper.py) | 1 跳过 |
| `tests/ops/functions/test_eigvals.py` | [CPU](pennylane_cpu/ops/functions/test_eigvals.py) | 1 跳过 |
| `tests/ops/functions/test_iterative_qpe.py` | [CPU](pennylane_cpu/ops/functions/test_iterative_qpe.py) / [暂缓](pennylane_deferred/ops/functions/test_iterative_qpe.py) | 1 通过 |
| `tests/ops/functions/test_map_wires.py` | [CPU](pennylane_cpu/ops/functions/test_map_wires.py) | 1 通过 |
| `tests/ops/functions/test_matrix.py` | [CPU](pennylane_cpu/ops/functions/test_matrix.py) / [暂缓](pennylane_deferred/ops/functions/test_matrix.py) | 1 跳过 |
| `tests/ops/functions/test_simplify.py` | [CPU](pennylane_cpu/ops/functions/test_simplify.py) | 1 通过 |
| `tests/ops/op_math/decompositions/test_ross_selinger.py` | [暂缓](pennylane_deferred/ops/op_math/decompositions/test_ross_selinger.py) | 暂缓，未运行 |
| `tests/ops/op_math/test_adjoint.py` | [CPU](pennylane_cpu/ops/op_math/test_adjoint.py) | 1 通过 |
| `tests/ops/op_math/test_adjoint2.py` | [暂缓](pennylane_deferred/ops/op_math/test_adjoint2.py) | 暂缓，未运行 |
| `tests/ops/op_math/test_change_op_basis.py` | [CPU](pennylane_cpu/ops/op_math/test_change_op_basis.py) | 1 失败 |
| `tests/ops/op_math/test_change_op_basis2.py` | [CPU](pennylane_cpu/ops/op_math/test_change_op_basis2.py) | 1 失败 |
| `tests/ops/op_math/test_condition.py` | [CPU](pennylane_cpu/ops/op_math/test_condition.py) | 1 跳过 |
| `tests/ops/op_math/test_controlled.py` | [CPU](pennylane_cpu/ops/op_math/test_controlled.py) | 1 通过 |
| `tests/ops/op_math/test_controlled2.py` | [暂缓](pennylane_deferred/ops/op_math/test_controlled2.py) | 暂缓，未运行 |
| `tests/ops/op_math/test_controlled_decompositions.py` | [CPU](pennylane_cpu/ops/op_math/test_controlled_decompositions.py) / [暂缓](pennylane_deferred/ops/op_math/test_controlled_decompositions.py) | 1 失败 |
| `tests/ops/op_math/test_controlled_ops.py` | [CPU](pennylane_cpu/ops/op_math/test_controlled_ops.py) / [暂缓](pennylane_deferred/ops/op_math/test_controlled_ops.py) | 1 通过 |
| `tests/ops/op_math/test_decompositions.py` | [CPU](pennylane_cpu/ops/op_math/test_decompositions.py) / [暂缓](pennylane_deferred/ops/op_math/test_decompositions.py) | 1 通过 |
| `tests/ops/op_math/test_evolution.py` | [CPU](pennylane_cpu/ops/op_math/test_evolution.py) | 1 失败 |
| `tests/ops/op_math/test_exp.py` | [CPU](pennylane_cpu/ops/op_math/test_exp.py) / [暂缓](pennylane_deferred/ops/op_math/test_exp.py) | 1 通过 |
| `tests/ops/op_math/test_linear_combination.py` | [CPU](pennylane_cpu/ops/op_math/test_linear_combination.py) | 1 通过 |
| `tests/ops/op_math/test_pow_op.py` | [CPU](pennylane_cpu/ops/op_math/test_pow_op.py) | 1 通过 |
| `tests/ops/op_math/test_prod.py` | [CPU](pennylane_cpu/ops/op_math/test_prod.py) / [暂缓](pennylane_deferred/ops/op_math/test_prod.py) | 1 通过 |
| `tests/ops/op_math/test_sprod.py` | [CPU](pennylane_cpu/ops/op_math/test_sprod.py) | 1 通过 |
| `tests/ops/op_math/test_sum.py` | [CPU](pennylane_cpu/ops/op_math/test_sum.py) | 1 通过 |
| `tests/ops/qubit/test_arithmetic_ops.py` | [CPU](pennylane_cpu/ops/qubit/test_arithmetic_ops.py) | 1 通过 |
| `tests/ops/qubit/test_matrix_ops.py` | [CPU](pennylane_cpu/ops/qubit/test_matrix_ops.py) | 1 跳过 |
| `tests/ops/qubit/test_non_parametric_ops.py` | [CPU](pennylane_cpu/ops/qubit/test_non_parametric_ops.py) / [暂缓](pennylane_deferred/ops/qubit/test_non_parametric_ops.py) | 1 通过 |
| `tests/ops/qubit/test_observables.py` | [CPU](pennylane_cpu/ops/qubit/test_observables.py) | 1 通过 |
| `tests/ops/qubit/test_parametric_ops.py` | [CPU](pennylane_cpu/ops/qubit/test_parametric_ops.py) / [暂缓](pennylane_deferred/ops/qubit/test_parametric_ops.py) | 1 通过 |
| `tests/ops/qubit/test_qchem_ops.py` | [CPU](pennylane_cpu/ops/qubit/test_qchem_ops.py) | 1 通过 |
| `tests/ops/qubit/test_sparse.py` | [CPU](pennylane_cpu/ops/qubit/test_sparse.py) | 1 通过 |
| `tests/ops/qubit/test_special_unitary.py` | [CPU](pennylane_cpu/ops/qubit/test_special_unitary.py) | 1 失败 |
| `tests/ops/qubit/test_state_prep.py` | [CPU](pennylane_cpu/ops/qubit/test_state_prep.py) / [暂缓](pennylane_deferred/ops/qubit/test_state_prep.py) | 1 通过 |
| `tests/ops/test_channel_ops.py` | [CPU](pennylane_cpu/ops/test_channel_ops.py) | 1 通过 |
| `tests/ops/test_meta.py` | [CPU](pennylane_cpu/ops/test_meta.py) | 1 跳过 |
| `tests/ops/test_mid_measure.py` | [暂缓](pennylane_deferred/ops/test_mid_measure.py) | 暂缓，未运行 |
| `tests/ops/test_pauli_measure.py` | [暂缓](pennylane_deferred/ops/test_pauli_measure.py) | 暂缓，未运行 |
| `tests/optimize/test_adaptive.py` | [CPU](pennylane_cpu/optimize/test_adaptive.py) | 1 通过 |
| `tests/optimize/test_gradient_descent.py` | [CPU](pennylane_cpu/optimize/test_gradient_descent.py) | 1 通过 |
| `tests/optimize/test_momentum_qng.py` | [CPU](pennylane_cpu/optimize/test_momentum_qng.py) | 1 通过 |
| `tests/optimize/test_momentum_qng_qjit.py` | [CPU](pennylane_cpu/optimize/test_momentum_qng_qjit.py) / [暂缓](pennylane_deferred/optimize/test_momentum_qng_qjit.py) | 1 通过 |
| `tests/optimize/test_nesterov_momentum.py` | [CPU](pennylane_cpu/optimize/test_nesterov_momentum.py) | 1 通过 |
| `tests/optimize/test_optimize.py` | [CPU](pennylane_cpu/optimize/test_optimize.py) | 1 通过 |
| `tests/optimize/test_optimize_shot_adaptive.py` | [CPU](pennylane_cpu/optimize/test_optimize_shot_adaptive.py) | 1 失败 |
| `tests/optimize/test_qng.py` | [CPU](pennylane_cpu/optimize/test_qng.py) | 1 通过 |
| `tests/optimize/test_qng_qjit.py` | [CPU](pennylane_cpu/optimize/test_qng_qjit.py) / [暂缓](pennylane_deferred/optimize/test_qng_qjit.py) | 1 通过 |
| `tests/optimize/test_qnspsa.py` | [CPU](pennylane_cpu/optimize/test_qnspsa.py) | 1 通过 |
| `tests/optimize/test_reconstruct.py` | [CPU](pennylane_cpu/optimize/test_reconstruct.py) | 1 跳过 |
| `tests/optimize/test_riemannian_gradient_optimizer.py` | [CPU](pennylane_cpu/optimize/test_riemannian_gradient_optimizer.py) | 1 失败 |
| `tests/optimize/test_rotoselect.py` | [CPU](pennylane_cpu/optimize/test_rotoselect.py) | 1 通过 |
| `tests/optimize/test_rotosolve.py` | [CPU](pennylane_cpu/optimize/test_rotosolve.py) | 1 通过 |
| `tests/optimize/test_spsa.py` | [CPU](pennylane_cpu/optimize/test_spsa.py) / [暂缓](pennylane_deferred/optimize/test_spsa.py) | 1 通过 |
| `tests/pauli/test_conversion.py` | [CPU](pennylane_cpu/pauli/test_conversion.py) | 1 通过 |
| `tests/qchem/openfermion_pyscf_tests/test_convert.py` | [CPU](pennylane_cpu/qchem/openfermion_pyscf_tests/test_convert.py) | could not import 'openfermion': No module named 'openfermion' |
| `tests/qchem/openfermion_pyscf_tests/test_dipole_of.py` | [CPU](pennylane_cpu/qchem/openfermion_pyscf_tests/test_dipole_of.py) | 1 跳过 |
| `tests/qchem/test_dipole.py` | [CPU](pennylane_cpu/qchem/test_dipole.py) | 1 通过 |
| `tests/qchem/test_hamiltonians.py` | [CPU](pennylane_cpu/qchem/test_hamiltonians.py) | 1 通过 |
| `tests/qchem/test_structure.py` | [CPU](pennylane_cpu/qchem/test_structure.py) | 1 通过 |
| `tests/resource/test_analyze.py` | [暂缓](pennylane_deferred/resource/test_analyze.py) | 暂缓，未运行 |
| `tests/resource/test_estimate.py` | [暂缓](pennylane_deferred/resource/test_estimate.py) | 暂缓，未运行 |
| `tests/resource/test_mlir_specs.py` | [暂缓](pennylane_deferred/resource/test_mlir_specs.py) | 暂缓，未运行 |
| `tests/resource/test_specs.py` | [暂缓](pennylane_deferred/resource/test_specs.py) | 暂缓，未运行 |
| `tests/resource/test_track.py` | [暂缓](pennylane_deferred/resource/test_track.py) | 暂缓，未运行 |
| `tests/shadow/test_shadow_class.py` | [CPU](pennylane_cpu/shadow/test_shadow_class.py) | 1 失败 |
| `tests/shadow/test_shadow_entropies.py` | [CPU](pennylane_cpu/shadow/test_shadow_entropies.py) | 1 失败 |
| `tests/shadow/test_shadow_transforms.py` | [CPU](pennylane_cpu/shadow/test_shadow_transforms.py) | 1 失败 |
| `tests/tape/test_plxpr_conversion.py` | [CPU](pennylane_cpu/tape/test_plxpr_conversion.py) | 1 跳过 |
| `tests/tape/test_tape.py` | [CPU](pennylane_cpu/tape/test_tape.py) | 1 通过 |
| `tests/templates/embeddings/test_amplitude.py` | [CPU](pennylane_cpu/templates/embeddings/test_amplitude.py) | 228 通过，5 失败，21 跳过 |
| `tests/templates/embeddings/test_angle.py` | [CPU](pennylane_cpu/templates/embeddings/test_angle.py) | 8 通过，2 跳过 |
| `tests/templates/embeddings/test_basis.py` | [CPU](pennylane_cpu/templates/embeddings/test_basis.py) | 4 通过 |
| `tests/templates/embeddings/test_iqp_emb.py` | [CPU](pennylane_cpu/templates/embeddings/test_iqp_emb.py) | 11 通过，5 跳过 |
| `tests/templates/embeddings/test_qaoa_emb.py` | [CPU](pennylane_cpu/templates/embeddings/test_qaoa_emb.py) | 12 通过，9 跳过 |
| `tests/templates/layers/test_basic_entangler.py` | [CPU](pennylane_cpu/templates/layers/test_basic_entangler.py) | 1 通过 |
| `tests/templates/layers/test_gate_fabric.py` | [CPU](pennylane_cpu/templates/layers/test_gate_fabric.py) | 1 通过 |
| `tests/templates/layers/test_particle_conserving_u1.py` | [CPU](pennylane_cpu/templates/layers/test_particle_conserving_u1.py) | 1 通过 |
| `tests/templates/layers/test_particle_conserving_u2.py` | [CPU](pennylane_cpu/templates/layers/test_particle_conserving_u2.py) | 1 通过 |
| `tests/templates/layers/test_random.py` | [CPU](pennylane_cpu/templates/layers/test_random.py) | 1 通过 |
| `tests/templates/layers/test_simplified_twodesign.py` | [CPU](pennylane_cpu/templates/layers/test_simplified_twodesign.py) | 1 通过 |
| `tests/templates/layers/test_strongly_entangling.py` | [CPU](pennylane_cpu/templates/layers/test_strongly_entangling.py) | 1 通过 |
| `tests/templates/state_preparations/test_arbitrary_state_prep.py` | [CPU](pennylane_cpu/templates/state_preparations/test_arbitrary_state_prep.py) | 1 通过 |
| `tests/templates/state_preparations/test_cosine_window.py` | [CPU](pennylane_cpu/templates/state_preparations/test_cosine_window.py) | 1 通过 |
| `tests/templates/state_preparations/test_mottonen_state_prep.py` | [CPU](pennylane_cpu/templates/state_preparations/test_mottonen_state_prep.py) | 1 通过 |
| `tests/templates/state_preparations/test_multiplexer_state_prep.py` | [CPU](pennylane_cpu/templates/state_preparations/test_multiplexer_state_prep.py) | 1 通过 |
| `tests/templates/state_preparations/test_partial_unary.py` | [CPU](pennylane_cpu/templates/state_preparations/test_partial_unary.py) / [暂缓](pennylane_deferred/templates/state_preparations/test_partial_unary.py) | 1 通过 |
| `tests/templates/state_preparations/test_phase_gradient.py` | [CPU](pennylane_cpu/templates/state_preparations/test_phase_gradient.py) / [暂缓](pennylane_deferred/templates/state_preparations/test_phase_gradient.py) | 1 通过 |
| `tests/templates/state_preparations/test_qrom_state_prep.py` | [CPU](pennylane_cpu/templates/state_preparations/test_qrom_state_prep.py) | 1 通过 |
| `tests/templates/state_preparations/test_state_prep_mps.py` | [CPU](pennylane_cpu/templates/state_preparations/test_state_prep_mps.py) | 1 通过 |
| `tests/templates/state_preparations/test_sum_of_slaters.py` | [暂缓](pennylane_deferred/templates/state_preparations/test_sum_of_slaters.py) | 暂缓，未运行 |
| `tests/templates/state_preparations/test_superposition.py` | [CPU](pennylane_cpu/templates/state_preparations/test_superposition.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_adder.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_adder.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_incrementer.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_incrementer.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_left_classical_comparator.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_left_classical_comparator.py) / [暂缓](pennylane_deferred/templates/subroutines/arithmetic/test_left_classical_comparator.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_left_quantum_comparator.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_left_quantum_comparator.py) / [暂缓](pennylane_deferred/templates/subroutines/arithmetic/test_left_quantum_comparator.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_mod_exp.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_mod_exp.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_multiplier.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_multiplier.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_out_adder.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_out_adder.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_out_multiplier.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_out_multiplier.py) / [暂缓](pennylane_deferred/templates/subroutines/arithmetic/test_out_multiplier.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_out_poly.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_out_poly.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_out_square.py` | [暂缓](pennylane_deferred/templates/subroutines/arithmetic/test_out_square.py) | 暂缓，未运行 |
| `tests/templates/subroutines/arithmetic/test_phase_adder.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_phase_adder.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_semi_adder.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_semi_adder.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_signed_out_multiplier.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_signed_out_multiplier.py) | 1 通过 |
| `tests/templates/subroutines/arithmetic/test_signed_out_square.py` | [暂缓](pennylane_deferred/templates/subroutines/arithmetic/test_signed_out_square.py) | 暂缓，未运行 |
| `tests/templates/subroutines/arithmetic/test_temporary_and.py` | [CPU](pennylane_cpu/templates/subroutines/arithmetic/test_temporary_and.py) / [暂缓](pennylane_deferred/templates/subroutines/arithmetic/test_temporary_and.py) | 1 通过 |
| `tests/templates/subroutines/qchem/test_all_singles_doubles.py` | [CPU](pennylane_cpu/templates/subroutines/qchem/test_all_singles_doubles.py) | 1 通过 |
| `tests/templates/subroutines/qchem/test_basis_rotation.py` | [CPU](pennylane_cpu/templates/subroutines/qchem/test_basis_rotation.py) / [暂缓](pennylane_deferred/templates/subroutines/qchem/test_basis_rotation.py) | 1 通过 |
| `tests/templates/subroutines/qchem/test_double_excitation.py` | [CPU](pennylane_cpu/templates/subroutines/qchem/test_double_excitation.py) | 1 通过 |
| `tests/templates/subroutines/qchem/test_kupccgsd.py` | [CPU](pennylane_cpu/templates/subroutines/qchem/test_kupccgsd.py) | 1 通过 |
| `tests/templates/subroutines/qchem/test_single_excitation.py` | [CPU](pennylane_cpu/templates/subroutines/qchem/test_single_excitation.py) | 1 通过 |
| `tests/templates/subroutines/qchem/test_uccsd.py` | [CPU](pennylane_cpu/templates/subroutines/qchem/test_uccsd.py) | 1 通过 |
| `tests/templates/subroutines/test_alias_sampling.py` | [CPU](pennylane_cpu/templates/subroutines/test_alias_sampling.py) | 1 通过 |
| `tests/templates/subroutines/test_alias_sampling_thc.py` | [CPU](pennylane_cpu/templates/subroutines/test_alias_sampling_thc.py) / [暂缓](pennylane_deferred/templates/subroutines/test_alias_sampling_thc.py) | 1 通过 |
| `tests/templates/subroutines/test_amplitude_amplification.py` | [CPU](pennylane_cpu/templates/subroutines/test_amplitude_amplification.py) / [暂缓](pennylane_deferred/templates/subroutines/test_amplitude_amplification.py) | 1 通过 |
| `tests/templates/subroutines/test_aqft.py` | [CPU](pennylane_cpu/templates/subroutines/test_aqft.py) | 1 通过 |
| `tests/templates/subroutines/test_arbitrary_unitary.py` | [CPU](pennylane_cpu/templates/subroutines/test_arbitrary_unitary.py) | 1 通过 |
| `tests/templates/subroutines/test_controlled_sequence.py` | [CPU](pennylane_cpu/templates/subroutines/test_controlled_sequence.py) | 1 通过 |
| `tests/templates/subroutines/test_fable.py` | [CPU](pennylane_cpu/templates/subroutines/test_fable.py) / [暂缓](pennylane_deferred/templates/subroutines/test_fable.py) | 1 跳过 |
| `tests/templates/subroutines/test_ffft.py` | [CPU](pennylane_cpu/templates/subroutines/test_ffft.py) | 1 失败 |
| `tests/templates/subroutines/test_flip_sign.py` | [CPU](pennylane_cpu/templates/subroutines/test_flip_sign.py) | 1 失败 |
| `tests/templates/subroutines/test_gqsp.py` | [CPU](pennylane_cpu/templates/subroutines/test_gqsp.py) | 1 跳过 |
| `tests/templates/subroutines/test_grover.py` | [CPU](pennylane_cpu/templates/subroutines/test_grover.py) | 1 通过 |
| `tests/templates/subroutines/test_hilbert_schmidt.py` | [CPU](pennylane_cpu/templates/subroutines/test_hilbert_schmidt.py) | 1 通过 |
| `tests/templates/subroutines/test_iqp.py` | [暂缓](pennylane_deferred/templates/subroutines/test_iqp.py) | 暂缓，未运行 |
| `tests/templates/subroutines/test_multix.py` | [CPU](pennylane_cpu/templates/subroutines/test_multix.py) / [暂缓](pennylane_deferred/templates/subroutines/test_multix.py) | 1 通过 |
| `tests/templates/subroutines/test_one_body_block_encoding.py` | [CPU](pennylane_cpu/templates/subroutines/test_one_body_block_encoding.py) | 1 通过 |
| `tests/templates/subroutines/test_permute.py` | [CPU](pennylane_cpu/templates/subroutines/test_permute.py) | 1 通过 |
| `tests/templates/subroutines/test_prepselprep.py` | [暂缓](pennylane_deferred/templates/subroutines/test_prepselprep.py) | 暂缓，未运行 |
| `tests/templates/subroutines/test_qft.py` | [CPU](pennylane_cpu/templates/subroutines/test_qft.py) | 1 通过 |
| `tests/templates/subroutines/test_qmc.py` | [CPU](pennylane_cpu/templates/subroutines/test_qmc.py) | 1 通过 |
| `tests/templates/subroutines/test_qpe.py` | [CPU](pennylane_cpu/templates/subroutines/test_qpe.py) | 1 通过 |
| `tests/templates/subroutines/test_qram.py` | [CPU](pennylane_cpu/templates/subroutines/test_qram.py) | 1 通过 |
| `tests/templates/subroutines/test_qrom.py` | [CPU](pennylane_cpu/templates/subroutines/test_qrom.py) / [暂缓](pennylane_deferred/templates/subroutines/test_qrom.py) | 1 失败 |
| `tests/templates/subroutines/test_qsvt.py` | [CPU](pennylane_cpu/templates/subroutines/test_qsvt.py) | 1 跳过 |
| `tests/templates/subroutines/test_qsvt_optax.py` | [CPU](pennylane_cpu/templates/subroutines/test_qsvt_optax.py) | 1 跳过 |
| `tests/templates/subroutines/test_qubitization.py` | [CPU](pennylane_cpu/templates/subroutines/test_qubitization.py) / [暂缓](pennylane_deferred/templates/subroutines/test_qubitization.py) | 1 失败 |
| `tests/templates/subroutines/test_qubitization_thc.py` | [CPU](pennylane_cpu/templates/subroutines/test_qubitization_thc.py) | 1 通过 |
| `tests/templates/subroutines/test_reflection.py` | [CPU](pennylane_cpu/templates/subroutines/test_reflection.py) / [暂缓](pennylane_deferred/templates/subroutines/test_reflection.py) | 1 通过 |
| `tests/templates/subroutines/test_select.py` | [CPU](pennylane_cpu/templates/subroutines/test_select.py) / [暂缓](pennylane_deferred/templates/subroutines/test_select.py) | 1 通过 |
| `tests/templates/subroutines/test_select_pauli_rot.py` | [CPU](pennylane_cpu/templates/subroutines/test_select_pauli_rot.py) | 1 通过 |
| `tests/templates/subroutines/test_select_thc.py` | [CPU](pennylane_cpu/templates/subroutines/test_select_thc.py) | 1 通过 |
| `tests/templates/subroutines/test_superposition_thc.py` | [CPU](pennylane_cpu/templates/subroutines/test_superposition_thc.py) / [暂缓](pennylane_deferred/templates/subroutines/test_superposition_thc.py) | 1 通过 |
| `tests/templates/subroutines/time_evolution/test_approx_time_evolution.py` | [CPU](pennylane_cpu/templates/subroutines/time_evolution/test_approx_time_evolution.py) | 1 通过 |
| `tests/templates/subroutines/time_evolution/test_commuting_evolution.py` | [CPU](pennylane_cpu/templates/subroutines/time_evolution/test_commuting_evolution.py) | 1 通过 |
| `tests/templates/subroutines/time_evolution/test_qdrift.py` | [CPU](pennylane_cpu/templates/subroutines/time_evolution/test_qdrift.py) / [暂缓](pennylane_deferred/templates/subroutines/time_evolution/test_qdrift.py) | 1 通过 |
| `tests/templates/subroutines/time_evolution/test_trotter.py` | [CPU](pennylane_cpu/templates/subroutines/time_evolution/test_trotter.py) / [暂缓](pennylane_deferred/templates/subroutines/time_evolution/test_trotter.py) | 1 通过 |
| `tests/templates/subroutines/time_evolution/test_trotter_cdf.py` | [暂缓](pennylane_deferred/templates/subroutines/time_evolution/test_trotter_cdf.py) | 暂缓，未运行 |
| `tests/templates/subroutines/time_evolution/test_trotter_cgf.py` | [暂缓](pennylane_deferred/templates/subroutines/time_evolution/test_trotter_cgf.py) | 暂缓，未运行 |
| `tests/templates/subroutines/time_evolution/test_trotter_vibronic.py` | [CPU](pennylane_cpu/templates/subroutines/time_evolution/test_trotter_vibronic.py) | 1 通过 |
| `tests/templates/swapnetworks/test_ccl2.py` | [CPU](pennylane_cpu/templates/swapnetworks/test_ccl2.py) | 1 通过 |
| `tests/templates/tensornetworks/test_MERA.py` | [CPU](pennylane_cpu/templates/tensornetworks/test_MERA.py) | 1 通过 |
| `tests/templates/tensornetworks/test_MPS.py` | [CPU](pennylane_cpu/templates/tensornetworks/test_MPS.py) | 1 失败 |
| `tests/templates/tensornetworks/test_TTN.py` | [CPU](pennylane_cpu/templates/tensornetworks/test_TTN.py) | 1 通过 |
| `tests/templates/test_subroutine.py` | [CPU](pennylane_cpu/templates/test_subroutine.py) / [暂缓](pennylane_deferred/templates/test_subroutine.py) | 1 失败 |
| `tests/test_allocation.py` | [CPU](pennylane_cpu/test_allocation.py) | 1 跳过 |
| `tests/test_compiler.py` | [暂缓](pennylane_deferred/test_compiler.py) | 暂缓，未运行 |
| `tests/test_queuing.py` | [CPU](pennylane_cpu/test_queuing.py) | 1 跳过 |
| `tests/test_return_types.py` | [CPU](pennylane_cpu/test_return_types.py) | 1 通过 |
| `tests/test_return_types_legacy.py` | [暂缓](pennylane_deferred/test_return_types_legacy.py) | 暂缓，未运行 |
| `tests/test_return_types_qnode.py` | [CPU](pennylane_cpu/test_return_types_qnode.py) | 1 通过 |
| `tests/test_tensor_measurements.py` | [CPU](pennylane_cpu/test_tensor_measurements.py) | 1 失败 |
| `tests/test_vqe.py` | [CPU](pennylane_cpu/test_vqe.py) / [暂缓](pennylane_deferred/test_vqe.py) | 1 通过 |
| `tests/testing/test_capture.py` | [CPU](pennylane_cpu/testing/test_capture.py) | 1 跳过 |
| `tests/transforms/decompositions/test_cliffordt_transform.py` | [CPU](pennylane_cpu/transforms/decompositions/test_cliffordt_transform.py) / [暂缓](pennylane_deferred/transforms/decompositions/test_cliffordt_transform.py) | 1 通过 |
| `tests/transforms/decompositions/test_crz_phase_gradient.py` | [CPU](pennylane_cpu/transforms/decompositions/test_crz_phase_gradient.py) / [暂缓](pennylane_deferred/transforms/decompositions/test_crz_phase_gradient.py) | 1 通过 |
| `tests/transforms/decompositions/test_gridsynth.py` | [暂缓](pennylane_deferred/transforms/decompositions/test_gridsynth.py) | 暂缓，未运行 |
| `tests/transforms/decompositions/test_phase_gradient_state_prep_decomp.py` | [CPU](pennylane_cpu/transforms/decompositions/test_phase_gradient_state_prep_decomp.py) / [暂缓](pennylane_deferred/transforms/decompositions/test_phase_gradient_state_prep_decomp.py) | 1 失败 |
| `tests/transforms/decompositions/test_rz_phase_gradient.py` | [CPU](pennylane_cpu/transforms/decompositions/test_rz_phase_gradient.py) / [暂缓](pennylane_deferred/transforms/decompositions/test_rz_phase_gradient.py) | 1 通过 |
| `tests/transforms/decompositions/test_select_pauli_rot_phase_gradient.py` | [CPU](pennylane_cpu/transforms/decompositions/test_select_pauli_rot_phase_gradient.py) / [暂缓](pennylane_deferred/transforms/decompositions/test_select_pauli_rot_phase_gradient.py) | 1 通过 |
| `tests/transforms/intermediate_reps/test_parity_matrix.py` | [CPU](pennylane_cpu/transforms/intermediate_reps/test_parity_matrix.py) | 1 跳过 |
| `tests/transforms/intermediate_reps/test_phase_polynomial.py` | [CPU](pennylane_cpu/transforms/intermediate_reps/test_phase_polynomial.py) | 1 跳过 |
| `tests/transforms/test_batch_input.py` | [CPU](pennylane_cpu/transforms/test_batch_input.py) | 1 通过 |
| `tests/transforms/test_batch_params.py` | [CPU](pennylane_cpu/transforms/test_batch_params.py) | 1 通过 |
| `tests/transforms/test_batch_partial.py` | [CPU](pennylane_cpu/transforms/test_batch_partial.py) | 1 通过 |
| `tests/transforms/test_broadcast_expand.py` | [CPU](pennylane_cpu/transforms/test_broadcast_expand.py) | 1 失败 |
| `tests/transforms/test_classical_jacobian.py` | [CPU](pennylane_cpu/transforms/test_classical_jacobian.py) | 1 跳过 |
| `tests/transforms/test_combine_global_phases.py` | [CPU](pennylane_cpu/transforms/test_combine_global_phases.py) / [暂缓](pennylane_deferred/transforms/test_combine_global_phases.py) | 1 通过 |
| `tests/transforms/test_commutation_dag.py` | [CPU](pennylane_cpu/transforms/test_commutation_dag.py) | 1 跳过 |
| `tests/transforms/test_compile.py` | [CPU](pennylane_cpu/transforms/test_compile.py) | 1 跳过 |
| `tests/transforms/test_decomp_inspector.py` | [CPU](pennylane_cpu/transforms/test_decomp_inspector.py) | 1 跳过 |
| `tests/transforms/test_decompose_transform_graph.py` | [CPU](pennylane_cpu/transforms/test_decompose_transform_graph.py) / [暂缓](pennylane_deferred/transforms/test_decompose_transform_graph.py) | 1 跳过 |
| `tests/transforms/test_defer_measurements.py` | [CPU](pennylane_cpu/transforms/test_defer_measurements.py) | 1 通过 |
| `tests/transforms/test_diagonalize_measurements.py` | [CPU](pennylane_cpu/transforms/test_diagonalize_measurements.py) | 1 失败 |
| `tests/transforms/test_dynamic_one_shot.py` | [CPU](pennylane_cpu/transforms/test_dynamic_one_shot.py) | 1 失败 |
| `tests/transforms/test_optimization/test_cancel_inverses.py` | [CPU](pennylane_cpu/transforms/test_optimization/test_cancel_inverses.py) | 1 通过 |
| `tests/transforms/test_optimization/test_commute_controlled.py` | [CPU](pennylane_cpu/transforms/test_optimization/test_commute_controlled.py) | 1 通过 |
| `tests/transforms/test_optimization/test_merge_amplitude_embedding.py` | [CPU](pennylane_cpu/transforms/test_optimization/test_merge_amplitude_embedding.py) | 1 通过 |
| `tests/transforms/test_optimization/test_merge_rotations.py` | [CPU](pennylane_cpu/transforms/test_optimization/test_merge_rotations.py) | 1 通过 |
| `tests/transforms/test_optimization/test_pattern_matching.py` | [CPU](pennylane_cpu/transforms/test_optimization/test_pattern_matching.py) | 1 通过 |
| `tests/transforms/test_optimization/test_single_qubit_fusion.py` | [CPU](pennylane_cpu/transforms/test_optimization/test_single_qubit_fusion.py) | 1 通过 |
| `tests/transforms/test_optimization/test_undo_swaps.py` | [CPU](pennylane_cpu/transforms/test_optimization/test_undo_swaps.py) | 1 通过 |
| `tests/transforms/test_qmc_transform.py` | [CPU](pennylane_cpu/transforms/test_qmc_transform.py) | 1 通过 |
| `tests/transforms/test_sign_expand.py` | [CPU](pennylane_cpu/transforms/test_sign_expand.py) | 20 通过 |
| `tests/transforms/test_split_non_commuting.py` | [CPU](pennylane_cpu/transforms/test_split_non_commuting.py) | 1 通过 |
| `tests/transforms/test_split_to_single_terms.py` | [暂缓](pennylane_deferred/transforms/test_split_to_single_terms.py) | 暂缓，未运行 |
| `tests/transforms/test_transpile.py` | [CPU](pennylane_cpu/transforms/test_transpile.py) | 1 通过 |
| `tests/transforms/test_unitary_to_rot.py` | [CPU](pennylane_cpu/transforms/test_unitary_to_rot.py) | 1 跳过 |
| `tests/transforms/zx/test_converter.py` | [CPU](pennylane_cpu/transforms/zx/test_converter.py) | could not import 'pyzx': No module named 'pyzx' |
| `tests/transforms/zx/test_optimize_t_count.py` | [CPU](pennylane_cpu/transforms/zx/test_optimize_t_count.py) | 1 跳过 |
| `tests/transforms/zx/test_push_hadamards.py` | [CPU](pennylane_cpu/transforms/zx/test_push_hadamards.py) | 1 跳过 |
| `tests/transforms/zx/test_reduce_non_clifford.py` | [CPU](pennylane_cpu/transforms/zx/test_reduce_non_clifford.py) | 1 跳过 |
| `tests/transforms/zx/test_todd.py` | [CPU](pennylane_cpu/transforms/zx/test_todd.py) | 1 跳过 |
| `tests/workflow/interfaces/execute/test_autograd.py` | [CPU](pennylane_cpu/workflow/interfaces/execute/test_autograd.py) / [暂缓](pennylane_deferred/workflow/interfaces/execute/test_autograd.py) | 1 通过 |
| `tests/workflow/interfaces/execute/test_execute.py` | [CPU](pennylane_cpu/workflow/interfaces/execute/test_execute.py) | 1 跳过 |
| `tests/workflow/interfaces/execute/test_jax.py` | [CPU](pennylane_cpu/workflow/interfaces/execute/test_jax.py) / [暂缓](pennylane_deferred/workflow/interfaces/execute/test_jax.py) | 1 通过 |
| `tests/workflow/interfaces/execute/test_jax_jit.py` | [CPU](pennylane_cpu/workflow/interfaces/execute/test_jax_jit.py) | 1 通过 |
| `tests/workflow/interfaces/execute/test_torch.py` | [CPU](pennylane_cpu/workflow/interfaces/execute/test_torch.py) / [暂缓](pennylane_deferred/workflow/interfaces/execute/test_torch.py) | 1 通过 |
| `tests/workflow/interfaces/legacy_devices_integration/test_execute_legacy.py` | [暂缓](pennylane_deferred/workflow/interfaces/legacy_devices_integration/test_execute_legacy.py) | 暂缓，未运行 |
| `tests/workflow/interfaces/qnode/test_autograd_qnode.py` | [CPU](pennylane_cpu/workflow/interfaces/qnode/test_autograd_qnode.py) | 1 通过 |
| `tests/workflow/interfaces/qnode/test_autograd_qnode_shot_vector.py` | [CPU](pennylane_cpu/workflow/interfaces/qnode/test_autograd_qnode_shot_vector.py) | 1 通过 |
| `tests/workflow/interfaces/qnode/test_jax_jit_qnode.py` | [CPU](pennylane_cpu/workflow/interfaces/qnode/test_jax_jit_qnode.py) / [暂缓](pennylane_deferred/workflow/interfaces/qnode/test_jax_jit_qnode.py) | 1 通过 |
| `tests/workflow/interfaces/qnode/test_jax_qnode.py` | [CPU](pennylane_cpu/workflow/interfaces/qnode/test_jax_qnode.py) / [暂缓](pennylane_deferred/workflow/interfaces/qnode/test_jax_qnode.py) | 1 通过 |
| `tests/workflow/interfaces/qnode/test_jax_qnode_shot_vector.py` | [CPU](pennylane_cpu/workflow/interfaces/qnode/test_jax_qnode_shot_vector.py) | 1 通过 |
| `tests/workflow/interfaces/qnode/test_qnode_integration_all.py` | [CPU](pennylane_cpu/workflow/interfaces/qnode/test_qnode_integration_all.py) | 1 通过 |
| `tests/workflow/interfaces/qnode/test_torch_qnode.py` | [CPU](pennylane_cpu/workflow/interfaces/qnode/test_torch_qnode.py) | 1 通过 |
| `tests/workflow/interfaces/test_jacobian_products.py` | [CPU](pennylane_cpu/workflow/interfaces/test_jacobian_products.py) / [暂缓](pennylane_deferred/workflow/interfaces/test_jacobian_products.py) | 1 失败 |
| `tests/workflow/interfaces/test_transform_program_integration.py` | [CPU](pennylane_cpu/workflow/interfaces/test_transform_program_integration.py) | 1 通过 |
| `tests/workflow/test_construct_batch.py` | [CPU](pennylane_cpu/workflow/test_construct_batch.py) / [暂缓](pennylane_deferred/workflow/test_construct_batch.py) | 1 通过 |
| `tests/workflow/test_construct_execution_config.py` | [CPU](pennylane_cpu/workflow/test_construct_execution_config.py) / [暂缓](pennylane_deferred/workflow/test_construct_execution_config.py) | 1 跳过 |
| `tests/workflow/test_construct_tape.py` | [CPU](pennylane_cpu/workflow/test_construct_tape.py) | 1 跳过 |
| `tests/workflow/test_get_best_diff_method.py` | [CPU](pennylane_cpu/workflow/test_get_best_diff_method.py) / [暂缓](pennylane_deferred/workflow/test_get_best_diff_method.py) | 1 跳过 |
| `tests/workflow/test_get_compile_pipeline.py` | [CPU](pennylane_cpu/workflow/test_get_compile_pipeline.py) / [暂缓](pennylane_deferred/workflow/test_get_compile_pipeline.py) | 1 跳过 |
| `tests/workflow/test_marker.py` | [暂缓](pennylane_deferred/workflow/test_marker.py) | 暂缓，未运行 |
| `tests/workflow/test_qnode.py` | [CPU](pennylane_cpu/workflow/test_qnode.py) / [暂缓](pennylane_deferred/workflow/test_qnode.py) | 1 通过 |
| `tests/workflow/test_qnode_legacy.py` | [CPU](pennylane_cpu/workflow/test_qnode_legacy.py) / [暂缓](pennylane_deferred/workflow/test_qnode_legacy.py) | 1 通过 |

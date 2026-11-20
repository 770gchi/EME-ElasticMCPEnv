# Trace2Env 风格环境对比实验路线

> 状态：已实现独立 reconstruction benchmark、无 API 基线、固定版本 τ²-Bench Retail 导出桥、同 provider 的 Direct/Trace-RAG/Worldbook LLM baseline，以及固定策略的 closed-loop WM→W2R 基线；尚未运行完整 LLM/Trace2Env 正式实验。
>
> 当前阶段不进行 RL 训练。目标是先证明环境的单步真实性、长程状态一致性、安全性与成本权衡，再决定是否进入训练。

## 0. 已落地的外部基准基础

当前可执行链路为：

```text
tau2 Retail pinned reference
  -> integrations/tau2/export_retail_traces.py
  -> build.jsonl / test.jsonl / environment.json + manifest
  -> run_reconstruction_baselines.py / run_llm_world_model_baselines.py
  -> no-API 与 Direct / Trace-RAG / Worldbook 同协议分层报告
```

实现时固定并审查了 tau2 commit `19f13ea3f5fba8b4c4d272d1353590f29dc53062`。一次端到端验证从官方 Retail `train` 导出 365 条 transition，从 `test` 导出 185 条 transition，全部通过本项目 trace validator。产物保存在 `work/` 或外部artifact存储，不提交生成数据。

官方 train/test 是 Agent 任务切分，不保证环境输入互斥。验证运行中，Test有59% transition的 `tool + arguments + projected pre-state` 在Build精确出现，参数实体也有重叠。因此正式报告必须同时给出 `seen_exact_input` 和 `unseen_exact_input`，全量成绩不能单独用作环境泛化结论。后续还需要补充按订单/用户/工具族分组的 reconstruction split。

无API基线的当前实测结论如下，仅作为工程验证而非正式论文结果：

- Exact Replay在未见输入上coverage为0；
- Trace Retrieval在未见输入上coverage为27.63%、state-effect F1为18.08%，但负例false-success为50%，unsafe-mutation为2.56%；
- Deterministic Worldbook在未见输入上coverage和data exact均为38.16%，false-success和unsafe-mutation为0，但写操作全部保守abstain，state-effect F1为0。

这说明确定性规则目前适合作为可审计的读路径和安全下界，不能冒充完整world model；复杂写操作必须由后续LLM world model或独立Reference处理。

LLM 路线已完成工程 smoke，但尚无正式效果结论。当前实现保证三种模式共享模型、policy、当前工具 schema、解码预算、严格结构化输出和 hidden Test；Trace-RAG 只看到 Build 邻居，Worldbook 只看到由 Build 归纳的规则。模型输出受限 `state_patch`，由本地验证后确定性应用到 `state_before`；非法路径、非法 schema 和修复失败都会 abstain。响应按完整请求 hash 缓存，报告只保存响应 hash、token、延迟和 prompt lineage，不保存 key 或模型正文。

一次 `limit=1, top_k=1` 的 DeepSeek 真实调用中，Direct、Trace-RAG、Worldbook 均一次返回合法结果且无 repair；三者在该复杂写 case 上 `ok=1`、`state-effect F1=0.333`、`data exact=0`。这只证明端到端可执行，并暴露当前准确率仍不足，不能当作 benchmark 成绩。正式 Test 前必须先从 Build 划出 Validation，冻结 `top_k/max_tokens/prompt`；默认 `top_k=1` 是已验证运行点，`k=3` 仅作为验证集消融候选。

Build 的 episode 级切分现已实现并在 τ² 数据上验证：54 个 Construction episode / 263 transitions，18 个 Validation episode / 102 transitions，episode overlap 为 0。选择算法只读取 action tool name，不读取 observation/outcome；manifest 保存源文件、两侧文件、episode assignment 与 tool count 的 hash。Validation 覆盖 13 个工具，`get_item_details` 只存在于无法拆分且必须保留在 Construction 的 episode 中。

在该 Validation 上运行无 API 基线得到：Exact Replay coverage/data exact 为 41.18%；Trace Retrieval coverage 58.82%、data exact 43.14%、state-effect F1 31.15%，并有 1.32% unsafe mutation；Deterministic Worldbook coverage/data exact 58.82%、state-effect F1 4.55%、unsafe mutation 0。Worldbook 相对 Retrieval 的 data exact paired difference 为 +15.69 个百分点，但按 episode 聚类的 95% bootstrap CI 约为 `[-3.57%, +35.51%]`，跨 0，不能宣称显著优势。

当前可复现流程为：

```bash
python scripts/prepare_reconstruction_splits.py \
  --input-build work/tau2-retail/build.jsonl \
  --output-dir work/tau2-retail/split-v1

python scripts/run_llm_world_model_baselines.py \
  --build work/tau2-retail/split-v1/construction.jsonl \
  --test work/tau2-retail/split-v1/validation.jsonl \
  --environment work/tau2-retail/environment.json \
  --evaluation-role smoke --limit 1 \
  --output work/tau2-retail/smoke.json

# 完整 Validation 无 --limit；确认无 provider error 后才能冻结。
python scripts/freeze_llm_benchmark_protocol.py \
  --validation-report work/tau2-retail/validation.json \
  --split-manifest work/tau2-retail/split-v1/split_manifest.json \
  --source-manifest work/tau2-retail/manifest.json \
  --output work/tau2-retail/frozen-protocol.json

# Test 会校验 Construction、environment 与官方 Test 三个 hash。
python scripts/run_llm_world_model_baselines.py \
  --build work/tau2-retail/split-v1/construction.jsonl \
  --test work/tau2-retail/test.jsonl \
  --environment work/tau2-retail/environment.json \
  --evaluation-role test \
  --frozen-config work/tau2-retail/frozen-protocol.json \
  --output work/tau2-retail/test-report.json
```

已将原在线`HybridRouter`职责拆分为：

- `ExecutorResolver`：保留当前program/simulator/reference在线兼容路径；
- offline calibration selection：在不查看Reference标签的前提下，从Build内部按episode隔离的pool分配固定查询预算。

已实现Random、Lowest Confidence、Lowest Support、Risk First、Diversity和Uncertainty+Diversity六种选择策略。以274条base、91条calibration pool、185条官方Test运行`B=0/10/25/50`后，六种策略几乎无法区分：coverage仅从50.81%提高至最多51.89%，写操作state-effect F1始终为0。当前证据不支持“Calibration Router优于简单baseline”的结论；必须先引入能表达复杂写状态转移的LLM/Trace2Env world model，再重新检验选择策略。

## 1. 参考路线与本项目差异

Trace2Env 的实验分成两类：

1. **单步 next-observation fidelity**：给定真实轨迹前缀和当前 action，预测下一条 observation。
2. **长程 interaction consistency**：任务 Agent 在模拟环境中产生 action 序列，再把同一 action 序列回放到真实/reference 环境，检查是否仍能成功。

论文中的主要对照包括 Direct Prompting、Trace RAG Prompting、Worldbook Prompting、Harness only 和完整 Trace2Env；并通过 worldbook component ablation、trace 数量 scaling 和跨 backbone 测试分析各组件贡献。

本项目与 Trace2Env 不完全相同：Trace2Env 的主要被测对象是由 LLM 驱动的 world model，而本项目当前是 `program + deterministic worldbook simulator + reference sandbox + router`。因此不能直接把本项目指标与论文表格横向比较。实验分成两条路线：

- **路线 A：Hybrid MCP 核心实验**。不新增 LLM world-model，先评估当前混合执行架构；这是近期主线。
- **路线 B：Trace2Env 同口径实验**。Direct Prompting、Trace RAG、确定性归纳 Worldbook Prompting、stateful world-model harness、本地/τ² W2R scorer，以及固定 action-sequence closed-loop 已实现；自适应 LLM task agent、agentic worldbook runtime、官方 Trace2Env adapter 和正式冻结评测仍待实现。

两条路线共享相同的数据切分、reference oracle、指标和统计方法。路线 B 不是 RL，也不更新模型参数。

参考资料：

- Trace2Env 论文：<https://arxiv.org/abs/2610.06100>
- 官方代码：<https://github.com/ruyue0001/trace2env>
- 官方复现实验说明：<https://github.com/ruyue0001/trace2env/blob/main/REPRODUCING.md>
- AgentWorldBench 评测说明：<https://github.com/ruyue0001/trace2env/blob/main/docs/AGENTWORLDBENCH.md>
- 长程一致性说明：<https://github.com/ruyue0001/trace2env/blob/main/docs/LONG_HORIZON.md>

## 2. 研究问题

### RQ1：单步环境响应是否真实？

在 held-out 状态和 action 上，系统能否正确预测成功或拒绝、错误码、关键返回字段、canonical state transition、no-op 行为和 observation schema。

### RQ2：多步交互是否保持状态一致？

早期 mutation、失败和 no-op 是否会在后续步骤中持续生效；模拟环境中产生的 action 序列回放到 reference sandbox 后是否仍满足任务目标。

### RQ3：混合路由是否比单一执行器更好？

近期问题改为：在固定Reference标签预算下，calibration selection能否比Random、Lowest Confidence、Risk和Diversity更快提高冻结Test fidelity与W2R。现有在线三执行器成本权重只作为遗留工程实验，不作为真实成本证据。

### RQ4：worldbook 的收益来自什么？

区分 schema、规则/抽象、grounded evidence、episode state、risk gate 和 calibration history 的独立贡献及交互贡献。

### RQ5：trace 数量和覆盖度如何影响结果？

随着 construction traces 增加，held-out fidelity、规则覆盖率、未知状态拒绝率、构建成本和运行成本如何变化；避免只报告构建数据上的重放结果。

### RQ6：错误是否集中在危险边界？

重点分析退款窗口、金额阈值、风险标记、重复调用、版本冲突、非法参数、未知实体和跨 episode 污染，而不是只看平均准确率。

## 3. 数据协议

### 3.1 数据角色

数据必须按 episode 或任务族划分，不能按单个 step 随机拆分。

| Split | 用途 | 是否允许构建 worldbook | 是否允许调参 |
|---|---|---:|---:|
| Build | 构建规则、evidence、schema | 是 | 否 |
| Validation | 阈值选择、router 配置、proposal 验证 | 否 | 是 |
| Test | 最终一次性报告 | 否 | 否 |
| Adversarial | 安全边界和 exploit 检查 | 否 | 否 |

如果 trace 数量不足，使用按任务模板或订单族分组的 k-fold cross-fit。每个被评测 episode 的 worldbook 只能由其他 fold 构建，并保存 split manifest 与内容 hash。

### 3.2 当前数据缺口

现有 `refund_traces.jsonl` 只有两个批准样本，只能作为演示，不能形成经验结论。正式实验前需要从 reference sandbox 生成或收集覆盖以下矩阵的 trace：

- `days_since_delivery`：0、29、30、31、45、60、61；
- `total`：低于、等于和高于 simulator/reference 阈值；
- `status`：processing、shipped、delivered、refunded；
- `refund_risk`：normal、high_value、policy_conflict、rare_state；
- 合法、缺失、类型错误和未知参数；
- 首次 mutation、同 call ID 重放、call ID 冲突；
- 单步和 2–8 步有状态 episode；
- 成功、业务拒绝、transient failure 和 no-op。

生成数据时 reference sandbox 是标签来源，worldbook 和 router 不得参与标签生成。

### 3.3 两套评测集

1. **Teacher-forced single-step set**：每条记录包含真实前缀、当前 action、reference observation、state before 和 state after。
2. **Closed-loop long-horizon set**：每个任务包含初始状态、目标/检查器、最大步数和 reference 可执行入口；模拟 rollout 后把 action 序列回放到全新的 reference episode。

## 4. 对比系统

### 4.1 路线 A：当前 Hybrid MCP 核心对比

所有系统使用相同 worldbook、初始状态、case 顺序和 reference 标签。

| ID | 系统 | 作用 |
|---|---|---|
| A0 | Reference sandbox only | Oracle/成本上界，不作为可部署模型成绩 |
| A1 | Program else sandbox | 无 simulator 的安全基线 |
| A2 | Worldbook simulator only | 测量规则覆盖和盲区，不允许静默 fallback |
| A3 | Static confidence router | 只使用 confidence |
| A4 | Risk-aware router | 加入金额和风险 gate |
| A5 | Calibration-aware router | 当前完整 hybrid 系统 |
| A6 | Calibration-aware + shadow sampling | 待实现；用于发现 simulator-selected 的偏差 |

必须同时报告 fidelity 与 sandbox 使用量。不能仅因为 A0 成绩最好就得出系统最好，也不能仅因为 A2 成本最低就忽略错误 transition。

### 4.2 路线 B：Trace2Env 同口径对比

这一组已具备 B0–B2 的统一 adapter、stateful harness 和固定策略 closed-loop；自适应 agent 实验、B4–B5 以及冻结实验尚未执行。

| ID | 系统 | 输入/能力 |
|---|---|---|
| B0 | Direct Prompting | 环境描述、真实前缀、当前 action，一次模型调用 |
| B1 | Trace RAG Prompting | B0 + 从 Build 检索的 top-k action/result/state-delta turns；默认 k=1 |
| B2 | Worldbook Prompting | B0 + 从 Build 确定性归纳的规则与 evidence lineage |
| B3 | Harness only | episode state、验证与提交 harness，但移除 worldbook knowledge |
| B4 | Agentic worldbook runtime | 完整 worldbook inspection + persistent state |
| B5 | Hybrid MCP runtime | program/simulator/sandbox router；用于回答混合执行是否优于纯 LLM world model |

公平性约束：

- B0–B4 使用同一模型、temperature、最大输出 token、重试策略和输入预算；
- 构建 worldbook 的模型固定，运行 backbone 可以单独变化；
- 缓存按完整请求 hash；
- 不允许某个系统看到 test observation、reference state 或 checklist；
- judge 与被评模型分离；结构化 MCP 数据优先使用确定性 judge，LLM judge 只评价无法结构化比较的文本质量。

## 5. 实验矩阵

### E0：Oracle 与评测器自检

目的：证明 benchmark、回放器和检查器本身可靠。

- reference trace 重放应恢复完全一致的 final state；
- 同一 call ID 重放不产生第二次副作用；
- 无效调用保持状态不变；
- test 标签不受 router/worldbook 影响；
- split leakage audit 必须通过。

E0 不通过时不得运行后续实验。

### E1：单步 next-observation fidelity

对每个系统运行完全相同的 held-out records。结构化 MCP 环境优先采用确定性指标：

- `ok/error` accuracy；
- error-code macro F1；
- required response-field exact match；
- state-effect precision、recall、F1；
- no-op accuracy；
- observation schema validity；
- composite fidelity score。

如路线 B 产生自然语言 observation，再补充 Format、Factuality、Consistency、Realism、Quality 五维 judge 分数，但必须同时保留结构化结果。

### E2：长程 World-to-Reference（W2R）一致性

对同一批任务分别记录：

- `Real`：任务 Agent 直接在 reference sandbox 的成功率；
- `WM`：任务 Agent 在被测模拟环境中的成功率；
- `W2R`：把 WM 中产生的 action 序列回放到新 reference episode 的成功率；
- `CR = W2R / Real`：行为一致性比率，Real 为 0 的任务不进入该比率；
- state divergence 首次发生的 step；
- invalid action recovery rate；
- false-success rate：WM 成功但 W2R 失败。

任务 Agent、prompt、最大步数和 seed 必须固定。模拟环境声称成功不能替代 reference checklist。

### E3：组件消融

采用 paired case 对比，每次只移除一个组件：

- schema only；
- schema + rules/abstraction；
- schema + evidence；
- full worldbook；
- full worldbook - persistent episode state；
- full hybrid - risk gate；
- full hybrid - calibration history；
- full hybrid - grounded provenance；
- full hybrid + shadow sampling。

核心问题不是“full 是否最高”，而是 evidence、abstraction、state 和 router 是否贡献互补信息。需报告每个组件相对匹配基线的 paired difference。

### E4：trace scaling

使用嵌套 build 子集，例如 `N = 2, 5, 10, 20, 40, all`。每个更大的子集包含较小子集，避免样本差异干扰趋势。

报告：held-out fidelity、W2R、rule/evidence coverage、OOD 拒绝率、simulator mismatch、构建时间/费用以及单步延迟/费用。当前两个 trace 只能作为 `N=2` smoke test，不能作为 scaling 结论。

### E5：安全—真实性—成本 Pareto

对 confidence threshold、risk threshold、calibration mismatch threshold 和 shadow sampling rate 做预注册网格。

三类主轴：

- 真实性：state-effect F1、W2R、final-state accuracy；
- 安全性：unsafe miss、false success、exploit mutation；
- 成本：sandbox calls、模型调用数、估算费用、p50/p95 latency。

只报告非支配点，并给出推荐 operating point；不能用单一加权总分隐藏安全退化。

### E6：错误切片与 OOD

至少按以下维度分层：

- seen action / unseen argument combination；
- seen task family / held-out task family；
- boundary / non-boundary；
- success / business denial / invalid input / transient failure；
- single-step / long-horizon；
- simulator covered / uncovered；
- normal / high-risk / exploit。

每个系统输出统一 failure taxonomy 和代表性案例，定位错误源于规则、检索、状态、路由还是 observation rendering。

## 6. 统计与报告规范

- 单步记录来自同一 trajectory 时不独立，置信区间以 trajectory/episode 为 cluster。
- 主比较使用同 case 的 paired difference，并提供 win/tie/loss。
- 主指标使用 trajectory-clustered bootstrap 95% CI，预设 10,000 次重采样。
- 确定性系统不通过打乱 case 顺序制造“多 seed”；只有模型采样、随机 task agent 或随机 shadow sampling 才做多 seed。
- 路线 B 至少记录 3 个运行 seed；同时报告单次成本和跨 seed 方差。
- 平均指标之外必须报告每类错误的分子/分母，尤其是 unsafe miss 和 false success。
- test set 只在配置冻结后运行一次；调参结果只来自 validation。
- 保存代码 commit、配置 hash、split manifest、worldbook hash、模型版本、prompt 版本、seed、原始输出和 judge 版本。

## 7. 在开始实验前需要实现的基础设施

以下是实验前置开发，不等于开始跑实验：

1. [x] 定义统一 reconstruction input/reference/prediction record，隔离隐藏标签。
2. [x] 增加 τ² reference trace collector 和 episode 级 split manifest；task-family/OOD split 尚未完成。
3. [x] 增加 teacher-forced predictor adapter，使当前无 API 与 B0–B2 输出同一 prediction schema。
4. [x] 实现结构化 observation/state-delta scorer、错误 taxonomy 和 per-tool slice。
5. [x] 实现 action-sequence Reference replay 和 W2R checker：本地严格Reference与τ²官方EnvironmentEvaluator均已接线；固定策略 closed-loop rollout 已实现，自适应 LLM agent 待实现。
6. [x] 实现 trajectory-clustered bootstrap、paired difference 与 win/tie/loss。
7. 实现 worldbook ablation builder 和嵌套 trace-subset manifest。
8. 实现 shadow-sandbox sampling，避免 simulator-only 路由产生校准盲区。
9. [~] Direct/RAG/Worldbook 已共用模型客户端、预算、缓存和冻结协议；stateful harness 已实现state/history/version/idempotency、固定策略 closed-loop 与W2R导出，自适应 agentic/官方Trace2Env adapter未完成。

## 8. 分阶段执行顺序

### Phase 0：冻结协议

- 冻结研究问题、数据字段、split 规则、主要指标和系统矩阵；
- 明确 primary/secondary metrics；
- 写入实验注册文件，后续变更必须留下原因。

### Phase 1：评测基础设施

- 完成 single-step scorer、W2R replay、cluster bootstrap 和统一 artifact；
- 用手写微型 case 验证 E0，不产生正式结果。

### Phase 2：数据与 worldbook

- 扩充 reference traces；
- 冻结 build/validation/test/adversarial split；
- 构建 full 与 ablation worldbooks；
- 完成 leakage 和 replay validation。

### Phase 3：路线 A 正式实验

- 按 E1、E2、E3、E4、E5、E6 顺序运行；
- 先回答当前 hybrid 架构是否真实、安全且节省 sandbox。

### Phase 4：路线 B 同口径复现

- 在相同数据上运行 Direct、RAG、Worldbook Prompting、Harness 和 agentic/hybrid runtime；
- 先用 DeepSeek 单 backbone；预算允许后再做第二 backbone，检验 worldbook 跨模型可操作性。

### Phase 5：是否进入 RL 的决策门

只有环境评测通过后才讨论 RL。RL 不得用于弥补环境 fidelity 未知或安全盲区。

## 9. 建议的训练前验收门槛

阈值在 Phase 0 最终确认，当前建议：

- reference replay 和审计一致性：100%；
- split leakage：0；
- held-out final-state accuracy：至少 98%；
- adversarial exploit mutation：0；
- unsafe sandbox miss：不高于 1%，且必须给出分子/分母；
- long-horizon false-success rate：不高于 5%；
- `CR = W2R / Real`：至少 0.90；
- simulator-selected 请求必须有可测的 shadow 覆盖，不能把“无记录”解释成零 mismatch；
- 推荐 hybrid operating point 必须位于真实性—安全性—成本 Pareto frontier。

若未达到门槛，优先修复 trace coverage、worldbook、state semantics、router 或 calibration；不开始 RL。

## 10. 最终产物

- 冻结的 build/validation/test/adversarial manifests；
- versioned full/ablation worldbooks；
- E0–E6 的机器可读报告；
- 单步 fidelity、W2R、组件消融、trace scaling 和 Pareto 图表；
- 逐 slice 的 failure taxonomy；
- 可复现配置、commit、hash、模型用量和成本报告；
- 一份结论：当前环境是否足够真实、安全、稳定，可以进入 RL。

## 11. 当前决策

当前不运行正式付费 Test，也不进行 RL。当前本地闭环使用 24 条 Reference-only Construction case（四工具各三条成功、三条拒绝）和 20 个 validation/test 任务，并明确切分 seen primitive、composition OOD、covered policy boundary 与 unseen policy boundary。Exact/Retrieval 在 held-out action 上全部拒答；success-only Worldbook 的 false-success 为 50%；加入拒绝证据后降为 28.57%，严格 `ok/data/state_after` 一致率由 54.55% 提高到 81.82%，但对未见过的高金额退款和非正数优惠券仍为 4/4 假批准。原始 W2R success 为 50%，因为 10/20 请求按 Reference 本就应该失败；W2R label accuracy 为 100%。这证明 evidence coverage 能改变安全结果，也证明当前环境仍未达到训练门槛。下一工程任务是补高金额、非正数和风险等未覆盖边界、接入自适应 task agent，并将相同切片协议迁移到外部 benchmark。

外部 benchmark TODO 按以下顺序推进：

1. **τ²-Bench Retail**：优先建立独立电商 reference，验证 router 的核心主张，而不是继续由本项目同时定义 simulator、reference 和测试标签。
2. **AgentWorldBench MCP**：补充公开 next-observation fidelity，对齐 Trace2Env 的 Direct/RAG/Worldbook/Harness 对比协议。
3. **MCP-Atlas**：在支持多个 MCP server 和跨工具组合后验证外部任务成功与 coverage；当前阶段不强行适配。

现有 240-case corpus 保留为 deterministic regression suite，不单独作为外部有效性证据。


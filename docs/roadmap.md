# Hybrid MCP RL 完整项目路线图

## 1. 项目终态

本项目的目标不是做一个电商 MCP mock，也不是直接包装某个 RL 训练框架，而是形成一套可复现的混合环境研究系统：Agent 始终调用统一 MCP 工具；环境根据可执行性、证据覆盖、风险和成本，在 program、simulator、sandbox 之间选择执行器；sandbox 反馈能够校准 worldbook 和路由策略；同一环境可以生成训练数据、执行 rollout，并对环境真实性、任务效果、安全性和成本进行评测。

“完整项目”至少应同时满足以下条件：

1. **环境可信**：状态转移具备事务、幂等、隔离、回放和版本语义。
2. **模拟有据**：worldbook 可从 trace 构建，每条规则可追溯到证据，并能识别冲突和未知状态。
3. **路由可评测**：路由决策可解释、可配置，并能与基线策略比较准确率和成本。
4. **校准闭环完整**：sandbox 差异可以聚合、形成修复建议、离线验证和版本提升，但不会未经审核直接污染正式规则。
5. **接口真实可用**：通过真正的 MCP client/server transport 完成多轮调用，而不只是 Python 内部函数调用。
6. **训练可接入**：具备稳定的任务、trajectory、rollout、reward 和 verifier 接口，能够连接至少一种 SFT 和一种 online RL 后端。
7. **实验可复现**：数据版本、配置、随机种子、指标和报告完整，干净环境下可以复现实验。
8. **安全边界清楚**：不存在真实用户数据或默认生产写入路径，高风险操作必须 sandbox 或拒绝。

## 2. 当前基线

当前版本已完成 **M0–M6 以及 M7-A**。除冻结 benchmark 和可验证数据生成外，现已具备 framework-neutral observation/action/termination、分项 reward、完整 rollout artifact，以及 scripted/random/rule-based 三种 baseline。

| 能力 | 当前状态 | 主要缺口 |
|---|---|---|
| SQLite episode 状态 | 已实现事务、幂等、版本冲突、迁移和 action replay | 后续补充高并发压力测试 |
| 确定性工具 | 已实现 4 个及 canonical transition | 后续扩展业务领域和权限模型 |
| Worldbook simulator | 已实现 trace 构建、冲突分析和版本 manifest | 后续研究学习型规则归纳 |
| Reference sandbox | 已实现 executor adapter、timeout/retry/circuit breaker | 后续接入可选远端 reference |
| Router | 在线路径已明确为`ExecutorResolver`；另实现六种无标签泄漏的离线Reference查询策略与预算实验 | 当前确定性worldbook下策略无显著差异，需接LLM/Trace2Env后重新验证 |
| Calibration | 已实现聚合、proposal、replay、review、promotion、rollback | 后续增加人工审阅界面 |
| MCP | 已实现真实 stdio transport 和协议测试 | 后续补充更多客户端兼容矩阵 |
| Evaluation | 已实现冻结240-case corpus、τ² Retail桥、episode级Construction/Validation、无API与B0–B2 LLM baseline、stateful WM harness、本地task-family/OOD与policy-boundary closed-loop、失败taxonomy、paired cluster bootstrap、协议冻结/Test hash门禁、本地及τ²官方W2R replay | 实现外部task-family/OOD split、自适应LLM agent、官方Trace2Env/Hybrid正式长程指标 |
| Data generation | 已实现冻结任务、verifier、Mock/DeepSeek provider、审计流水线和两种 SFT adapter | 后续按预算扩展生成规模 |
| Training | 已实现 M7-A rollout/reward、三种 baseline、批量隔离与失败记录 | 缺少训练 adapter、checkpoint 与训练后冻结评测 |
| 工程化 | 基础测试和文档已具备 | 缺少 CI、类型/格式检查、发布和兼容矩阵 |

当前验收基线：`pytest -q` 为 173 个测试通过（以当前工作树最终回归为准）。M7-A 在 15 个冻结任务上，scripted 与 rule-based 均为 15/15 成功；seeded random 为 1/15，并自动报告 4 次 invalid、1 次 exploit。15 个 scripted artifact 转换后在独立本地 Reference 的 W2R 均成功。τ² 官方 evaluator 自检中，公开 gold action sequence 通过、故意缺失 mutation 的序列失败；该自检验证 evaluator 接线，不作为模型成绩。

## 3. 阶段总览与依赖

```text
M0 可运行 MVP（当前）
 |
 v
M1 可信状态内核
 |--------------------|
 v                    v
M2 Trace/Worldbook    M3 MCP 与 Sandbox 边界
 |                    |
 `---------+----------'
           v
M4 校准与规则生命周期
           |
           v
M5 路由策略与 Benchmark
           |
     +-----+------+
     v            v
M6 数据/SFT     M7 Rollout/Online RL
     +-----+------+
           v
M8 研究发布与完整项目验收
```

M1 是所有后续工作的状态语义基础。M2 和 M3 可以并行，但 M4 必须等待两者接口稳定。训练工作必须等待 M5 的环境 benchmark 达标，否则 agent 会学习环境漏洞而不是任务能力。

---

## 4. M1：可信状态内核

### 目标

把当前“能修改 SQLite”的环境升级为可用于长轨迹训练的可靠状态机。

### 工作项

- 定义 `Order`、`User`、`Refund`、`CouponLedger`、`Episode` 和 `Event` 的显式 schema。
- 增加订单状态机以及合法转换表。
- 使用退款表和 coupon ledger 替代仅靠订单字段/余额表达历史。
- 为有副作用的调用引入 `call_id` 与幂等键。
- 将一次工具调用的业务修改和 event 写入放在同一数据库事务内。
- 区分 validation error、policy denial、transient error 和 internal error。
- 实现 optimistic concurrency/version 字段，明确单 episode 并发策略。
- 实现真正的 replay：从 seed + event/action 重放，而非直接读取保存的 after snapshot。
- 增加数据库 schema version 和迁移入口。
- 支持内存数据库与持久 SQLite 文件两种运行模式。

### 建议新增接口

```text
StateRepository
  create_episode(seed, seed_version)
  snapshot(episode_id)
  apply_transition(episode_id, expected_version, transition)
  append_event(...)
  replay(episode_id, until_event=None)

Transition
  entity
  entity_id
  operation
  before_version
  patch
```

### 测试要求

- 状态机属性测试和边界值测试。
- 重复退款、重复发券、重复地址修改的幂等测试。
- 失败调用无部分写入的事务测试。
- episode 隔离、reset 和持久化重启测试。
- event replay 与在线执行最终状态完全一致。
- 并发版本冲突稳定返回结构化错误。

### 退出条件

- 状态变化测试覆盖所有工具的成功、拒绝和异常路径。
- 100 条随机合法轨迹 replay 后状态完全一致。
- 同一 `call_id` 重放不会产生第二次副作用。
- 任意失败调用都不会留下业务状态或孤立 event 的部分提交。

---

## 5. M2：Trace 与 Worldbook 构建流水线

### 目标

把手写 worldbook 升级为从历史 trace 得到、可验证、可版本化的环境模型。

### 工作项

- 定义版本化 `TraceEvent`、`EpisodeTrace` 和 `Observation` schema。
- 支持 JSONL 原生格式，并为常见 MCP trace 保留 adapter 接口。
- 完成 trace 清洗：参数归一化、敏感字段脱敏、action/result 配对、异常 trace 标记。
- 从相邻 state/observation 提取 transition delta。
- 按 tool、前置状态和结果模式聚类 trace。
- 生成候选规则的 preconditions、state effect、response contract 和 evidence IDs。
- 统计 support、conflict、coverage 和 held-out accuracy。
- 检测规则重叠、矛盾、不变量破坏和过宽 precondition。
- 定义 worldbook manifest、schema version、来源、构建配置和内容哈希。
- 将 worldbook 划分为 `candidate`、`validated`、`active`、`deprecated` 状态。
- 初期使用确定性归纳；LLM 只作为后续可选 proposer，不能绕过 verifier。

### 置信度起点

第一版使用可解释统计量，不直接使用模型自评：

```text
empirical_confidence = support / (support + conflict)
effective_confidence = empirical_confidence
                       * held_out_accuracy
                       * invariant_pass_rate
```

样本太少时应降低置信度或标记 `insufficient_evidence`，而不是把零冲突解释为完全可信。

### 产物

- `worldbook.schema.json`
- trace adapter 与 validator
- candidate builder
- replay validator
- manifest 与 build report
- 可复现的 train/validation/held-out trace split

### 退出条件

- 从原始 trace 到候选 worldbook 可以单命令完成。
- 每条 active 规则都能反查原始证据。
- 冲突规则不会自动进入 active。
- held-out trace 上报告 coverage、transition accuracy 和 observation accuracy。
- 使用相同输入、配置和 seed 可以生成相同内容哈希。

---

## 6. M3：真实 MCP 与 Sandbox 边界

### 目标

确保项目在真实协议边界上工作，并把 reference sandbox 抽象为可替换、受约束的执行器。

### 工作项

- 增加 stdio MCP client/server 端到端测试。
- 测试 `list_tools`、tool schema、结构化结果、错误序列化和 episode_id 传递。
- 增加启动、关闭、取消、超时和 server crash 测试。
- 定义统一 `Executor` protocol：`supports`、`preview`、`execute`、`health`。
- 将本地 reference policy 实现成一个 sandbox adapter。
- 为未来 remote MCP sandbox 保留 adapter，但默认关闭网络和生产凭据。
- 定义 timeout、retry、circuit breaker 和不可重试错误。
- 明确 sandbox 状态复制/回写策略，避免 simulator preview 污染真实 episode。
- 增加 capability negotiation 和工具 schema 版本校验。
- 对日志中的 token、地址、用户标识等字段提供可配置脱敏。

### 退出条件

- 四个工具都通过真实 MCP transport 调用测试。
- server 重启后，持久 episode 的状态和审计保持一致。
- timeout/crash 不会造成未知的部分提交。
- sandbox adapter 可以替换而不修改 router 与 service。
- 默认配置不允许连接生产 endpoint。

---

## 7. M4：校准、修复和规则生命周期

### 目标

把“记录一次差异”升级为可审计、可回滚的环境修复流程。

### 工作项

- 定义版本化 `CalibrationRecord` schema。
- 比较 success/error、关键响应字段、transition delta、不变量和后续可观察状态。
- 差异分类：
  - `missing_rule`
  - `overbroad_rule`
  - `wrong_precondition`
  - `wrong_state_effect`
  - `response_contract_mismatch`
  - `nondeterministic_reference`
  - `sandbox_failure`
- 按规则、工具、状态切片和错误类型聚合差异。
- 生成 rule patch proposal，但不直接修改 active worldbook。
- proposal 必须经过历史 evidence replay、held-out replay 和不变量验证。
- 增加人工 approve/reject 接口或 CLI。
- 通过验证的 candidate 生成新 worldbook version；旧版本可回滚。
- calibration record 保存 router/worldbook/sandbox 版本，保证可追溯。
- 防止 sandbox 单个异常结果导致规则退化，设置最小样本数和异常值策略。

### 规则晋升门槛示例

```text
candidate
  -> schema valid
  -> no invariant violation
  -> minimum evidence reached
  -> held-out accuracy threshold reached
  -> human/reviewer approval
  -> active
```

### 退出条件

- 一个已知 policy conflict 可以自动形成定位明确的 patch proposal。
- proposal 不通过回放时不能晋升。
- worldbook 升级和回滚均有测试。
- 每个线上结果可以定位到 executor、规则、证据、配置和版本。

---

## 8. M5：路由策略与正式 Benchmark

### 目标

回答项目的核心研究问题：在给定真实性、安全性和成本约束下，什么时候应使用 program、simulator 或 sandbox？

### 路由特征

- program capability 与参数 schema 合法性。
- worldbook 匹配规则数、置信度、支持数和冲突数。
- state novelty / out-of-distribution 指标。
- 操作风险等级、金额和不可逆性。
- 该规则历史 calibration error rate。
- executor 健康、延迟和成本。
- episode 已发生的异常或风险累计值。

### 必须实现的基线

1. `always_program_when_available_else_sandbox`
2. `always_sandbox`
3. `static_confidence_threshold`（当前策略的正规化版本）
4. `risk_and_calibration_aware`
5. 可选的 contextual bandit / learned router

学习型 router 不能直接取代安全硬约束；高风险不可逆操作仍需要 policy guardrail。

### Benchmark 组成

- 单步正常案例。
- 参数、权限和状态错误。
- 边界金额、边界日期和重复调用。
- 长轨迹状态依赖。
- worldbook 未覆盖和互相冲突案例。
- simulator exploit / reward hacking 案例。
- sandbox timeout 与错误恢复案例。
- 分布外状态和新工具 schema 案例。

### 核心指标

| 类别 | 指标 |
|---|---|
| 环境真实性 | final-state accuracy、transition accuracy、observation accuracy |
| 路由 | route accuracy、unsafe miss rate、unnecessary sandbox rate |
| 任务 | task success、tool error rate、steps to success |
| 校准 | mismatch rate、time-to-detection、repair acceptance rate |
| 成本 | sandbox calls、estimated/actual latency、monetary cost proxy |
| 安全 | exploit success rate、unauthorized mutation rate |

### 实验要求

- 固定 train/validation/test split，测试集不参与规则修复。
- 保存 seed、配置、代码版本、worldbook version 和原始结果。
- 报告均值、方差或置信区间，而不只报告单次 demo。
- 给出 fidelity–cost Pareto 曲线。
- 进行阈值、风险特征、校准和 evidence 数量的消融实验。

### 退出条件

- 至少 200 个案例和一组多步任务可重复执行。
- 状态正确率、安全错误率和 sandbox 成本均有自动报告。
- 至少四种路由基线完成同一测试集比较。
- 默认策略相对 always-sandbox 显著降低成本，同时达到预设安全门槛。
- exploit 测试不会悄悄修改未授权状态。

---

## 9. M6：任务与 SFT 数据流水线

### 目标

在不把 provider 绑定到环境内部的前提下，生成可验证的 Agentic SFT 数据。

### 工作项

- [x] 定义 `TaskSpec`：初始状态、用户请求、可用工具、成功条件、禁止条件和最大步数。
- [x] 从状态模板、trace 和困难切片生成任务。
- [x] 定义 provider-neutral message/tool-call trajectory schema。
- [x] 实现 deterministic task generator，以及 provider-neutral Mock/DeepSeek 可选生成插件。
- [x] 所有生成任务必须先在 reference environment 中验证可解性。
- [x] 实现 trajectory verifier：工具 schema、状态变化、任务成功、禁止行为和终止条件。
- [x] 去重近似任务，避免 train/test 泄漏。
- [x] 导出通用 JSONL，并实现 generic-messages 与 OpenAI-compatible SFT adapter。
- [x] 记录生成模型、prompt、temperature、seed、成本和 verifier 结果。
- [x] 对失败样本分类，而不是静默丢弃。

### 退出条件

- 无 API key 时仍可生成 deterministic 小数据集。
- 使用可选 LLM provider 时，环境核心代码无需修改。
- 所有进入 SFT 数据集的 trajectory 都通过代码 verifier。
- 可以从数据记录反查 task、worldbook、环境和 provider 版本。
- train/test 的订单、规则模板和表达形式具备可审计隔离。

---

## 10. M7：Rollout 与 Online RL 集成

### 目标

提供稳定的在线交互接口，并接入一种轻量 baseline 和一种正式训练后端。

### 工作项

- [x] 定义 observation：用户消息、工具 schema、工具结果、episode metadata。
- [x] 定义 action：assistant text、tool call、stop。
- [x] 明确 termination、truncation、invalid action 和 max steps。
- [x] 构建 reward components：
  - task success
  - final-state correctness
  - invalid/unauthorized call penalty
  - sandbox cost
  - unnecessary step penalty
  - exploit/unsafe mutation penalty
- [x] reward 与 verifier 分离，保存各分量而非只保存标量总分。
- [x] 增加 scripted、random 和 rule-based policy baseline。
- [x] 支持批量 episode、seed 控制、episode 隔离和失败记录；并发执行进入 M7-B。
- [x] 定义 rollout artifact，保存完整轨迹、路由、状态版本和 reward breakdown。
- [x] sandbox 只重试显式 transient 且 adapter 声明幂等安全的调用；half-open 只允许单个探测请求。
- [x] provider repair lineage 绑定最终成功请求，同时保留原始 prompt hash。
- [ ] 为 simulator 命中增加可配置 shadow-sandbox 抽检，覆盖普通风险订单 30/31/45/60/61 天边界，避免未观测规则被当作零偏差。
- [ ] 将 `configs/env/ecommerce.yaml` 接入统一环境工厂并校验 domain、tools、database；在接线前明确标记为声明性示例。
- [ ] M7-B trainer 与 rollout CLI 统一读取 `configs/train/online_rl.yaml`，保存解析后的配置和配置 hash。
- [x] 接入固定版本 `τ²-Bench Retail`：官方train/test动作可执行导出为canonical trace，含manifest/hash/状态投影/split审计；action sequence 可由官方`EnvironmentEvaluator`做DB/end-state W2R。尚未运行冻结后的Worldbook/Hybrid正式对比。
- [x] 拆分在线 `ExecutorResolver` 与离线 calibration selection；实现Random、Low Confidence、Low Support、Risk、Diversity、Uncertainty+Diversity固定预算对比，并保留“当前无策略优势”的负结果。
- [x] 本地闭环已接通24条Reference-only平衡Construction证据、20个固定action-sequence任务、task-family/OOD切片与独立Reference W2R。success-only Worldbook false-success为50%，policy-aware降至28.57%，但未见高金额退款/非正数优惠券仍4/4假批准，保留为明确的coverage缺口。
- [ ] 接入 `AgentWorldBench MCP`，实现统一 next-observation adapter，并对比 Direct Prompting、Trace RAG、Worldbook Prompting、Harness only、Trace2Env 和 Hybrid MCP。
- [ ] 在多领域 MCP 接口稳定后接入 `MCP-Atlas` 公共任务，评估真实 MCP server 上的任务成功、coverage、跨 server 组合和工具干扰；不将其作为当前单域 router 的首个验收门。
- 可选加入 Gymnasium wrapper，但核心环境不依赖离散 action space。
- 先接一个小规模/单机训练 adapter，再评估 OpenRLHF、VeRL 等大规模后端。
- 对训练后的 agent 在冻结测试环境和 adversarial tasks 上评测。

### 防止错误目标

- 不以 simulator 的宽松结果单独定义成功。
- reward 不能鼓励 agent 故意触发廉价但错误的 simulator 路由。
- 训练 agent 无权修改 worldbook 或 router 配置。
- sandbox 成本惩罚不能高到让 agent 回避必要的安全校准。

### 退出条件

- scripted/random baseline 可以批量运行并生成统一报告。
- rollout 中断后可以恢复或明确标记失败，不产生残缺 episode。
- 至少一种训练后端完成端到端小规模训练。
- 训练后策略在冻结测试集上优于 baseline，且安全指标没有退化。
- 所有训练结果可由配置、seed、checkpoint 和环境版本复现。

---

## 11. M8：研究发布与完整项目验收

### 工程化

- CI：Python 兼容矩阵、unit/integration/e2e 测试。
- formatter、linter、type checker 和依赖安全检查。
- benchmark smoke test 与慢速完整实验分开。
- 语义化版本、changelog、迁移说明和 release artifact。
- 配置 schema 校验，错误配置快速失败。
- 结构化日志、run ID、指标导出和失败诊断。
- 容器或锁文件保证安装可复现。
- 明确 license、贡献指南、数据许可和安全披露方式。

### 文档

- 架构与 ADR（关键设计决策记录）。
- worldbook/trace/task/calibration schema 参考。
- 新增 domain、tool、executor、router 的开发指南。
- MCP client/server 运行教程。
- benchmark 和论文实验复现指南。
- threat model、隐私边界与已知限制。

### 最终验收矩阵

```text
[ ] 干净环境一条命令安装
[ ] unit / integration / MCP e2e 全部通过
[ ] episode 事务、幂等、隔离和 replay 通过
[ ] trace -> worldbook -> validation 可复现
[ ] sandbox calibration -> proposal -> validation -> promotion 可演示
[ ] 四种以上 router 策略有正式对比报告
[x] benchmark 包含长轨迹、OOD 和 exploit cases
[ ] deterministic 数据生成和可选 LLM 数据生成均可用
[ ] rollout baseline 与一种 online RL 后端跑通
[x] 冻结测试集上报告 fidelity、task、安全和成本指标
[ ] 所有 artifact 可追溯到配置、数据、代码和环境版本
[ ] 默认不连接生产系统、不读取真实用户数据
```

---

## 12. 建议迭代拆分

以下按两周左右的工程迭代描述，不承诺日历时间；实际速度取决于数据和训练资源。

| 迭代 | 核心交付 | 对应里程碑 |
|---|---|---|
| S1 | schema、退款 ledger、事务、幂等键 | M1 |
| S2 | replay、持久化、并发和状态机测试 | M1 |
| S3 | trace schema、validator、delta 提取 | M2 |
| S4 | 规则归纳、冲突分析、worldbook manifest | M2 |
| S5 | MCP e2e、Executor protocol、sandbox adapter | M3 |
| S6 | calibration schema、聚合和 patch proposal | M4 |
| S7 | rule replay、promotion、rollback | M4 |
| S8 | benchmark 数据集和完整指标 | M5 |
| S9 | router baselines、Pareto 与消融 | M5 |
| S10 | TaskSpec、deterministic generation、verifier | M6 |
| S11 | LLM provider adapter 与 SFT export | M6 |
| S12 | rollout API、reward、baseline policies | M7 |
| S13 | 小规模 online RL adapter 与冻结测试 | M7 |
| S14 | CI、复现包、文档、release candidate | M8 |

## 13. 优先级与暂缓项

### P0：现在必须做

- M1 可信状态内核。
- Trace、worldbook、calibration 的版本化 schema。
- 真实 MCP transport 测试。
- 正式 benchmark 的数据模型与最小集。

### P1：环境稳定后做

- 自动规则归纳与 repair proposal。
- 多 router 基线和成本/正确率实验。
- TaskSpec、trajectory verifier、deterministic 数据生成。

### P2：有可靠 benchmark 后做

- LLM 辅助 worldbook proposal。
- SFT provider 和训练格式 adapter。
- Online RL、Gymnasium wrapper、分布式 rollout。
- 第二个业务领域。

### 当前明确暂缓

- 直接连接生产 MCP 或真实用户数据。
- 未经审核自动修改 active worldbook。
- 在环境真实性未达标前进行大规模 PPO/GRPO。
- 同时支持多个复杂训练框架。
- 为追求通用性过早引入浏览器、终端和软件工程多个领域。

## 14. 风险登记

| 风险 | 后果 | 缓解措施 |
|---|---|---|
| trace 有偏或覆盖不足 | worldbook 高置信但错误 | held-out validation、最小证据数、OOD 路由 |
| sandbox 也并非绝对正确 | 校准向错误方向修复 | 多次观测、reference version、人工审核 |
| agent 利用 simulator 漏洞 | RL 指标虚高 | 冻结 sandbox verifier、exploit benchmark |
| program/simulator/sandbox 状态语义不同 | 比较结果无意义 | canonical state/transition schema |
| 自动修复造成回归 | 历史任务失效 | replay suite、版本晋升与回滚 |
| sandbox 成本过高 | 训练不可扩展 | 风险分层、缓存只读结果、学习型路由 |
| benchmark 泄漏 | 研究结论不可信 | 数据 lineage、冻结测试集、模板隔离 |
| 过早绑定训练框架 | 环境设计受限 | provider/adapter protocol、先稳定核心接口 |
| 并发 rollout 污染 episode | 难复现和错误奖励 | episode namespace、事务和版本冲突 |

## 15. 下一步执行建议

第一个实现批次 **M1-A：状态与事务基础** 已完成：

1. 新增领域实体和 canonical transition schema。
2. 新增 `refunds` 与 `coupon_ledger` 表。
3. 为工具调用启用 `call_id` 幂等。
4. 将业务 mutation 和 event audit 合并为原子事务。
5. 实现 action-based replay。
6. 增加重复调用、回滚、重启和 replay 测试。

**M7-A 已完成**：observation/action/termination、独立分项 reward、完整 rollout artifact、scripted/random/rule-based baseline、批量隔离和失败记录均已验收。RL 继续暂缓；下一批次先完成 **E2-C：补齐高金额/风险边界证据、自适应 task agent 与外部 benchmark task-family/OOD closed-loop**，环境真实性达到验收门槛后再进入 M7-B。


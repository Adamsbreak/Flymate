# LangGraph Itinerary Agent Baseline Roadmap

## 当前阶段定位

当前分支目标收缩为：

> 建立一个可作为后续开发基准的 LangGraph 旅行规划业务 agent baseline。

本阶段只关注 `python/langgraph_travel` 内部的旅行规划能力，不处理前端、Chatbox、MCP、数据库持久化、完整对话 runtime 或长期用户画像。

## 已完成的 baseline 能力

- 行程需求解析：支持主题、必去点、避开项、节奏、每日偏好、餐饮偏好和地理锚点。
- 行程规划拆分：将景点检索、评分、单日规划、多日规划、时间窗口和路线摘要从 adapter 中逐步拆出。
- 时间窗口约束：统一处理到达日、返程日、上午/下午/晚上可用时段。
- 路线紧凑度：基于坐标覆盖、路线跨度、酒店锚点和跨区情况生成 route summary。
- 酒店锚点联动：酒店 agent 选出的坐标可以影响 itinerary agent 的景点排序。
- Critic 修订：支持时间窗口、路线过散、预算相关问题的基础回流修订。
- 修订去重保护：避免同类 itinerary violation 反复触发死循环。
- 预算估算补强：补充门票、本地交通、餐饮 fallback 估算。
- 测试保护：覆盖需求解析、行程规划、景点评分、检索 fallback、critic 时间窗口、路线紧凑度、预算估算等核心路径。

## 本阶段暂停的事项

这些事项已经被定义为下一阶段基础设施工程，不继续塞进当前 agent core：

- 产品级多轮对话持久化。
- Conversation Runtime。
- PostgreSQL 表结构落地。
- `conversation_id` / `turn_id` / `goal_id` / `state_snapshot_id` 生命周期管理。
- 完整 goal intent router：continue / modify / reset / new / switch。
- 长期用户画像和跨对话长期记忆。
- 完整 Agent Working Memory：run trace、round trace、context trace、revision attempt memory。

当前 agent core 只保留弱状态能力：

```text
输入：用户请求 + 当前 TravelPlanState / existing_state + 必要上下文
输出：更新后的 TravelPlanState / agent outputs / critic result
```

持久化、多目标管理和长期记忆后续交给外层 runtime。

## 后续 Roadmap

### Phase A：Conversation Runtime 与持久化

- 新增 conversations / conversation_turns / goals / goal_state_snapshots。
- 在 agent core 外层封装 runtime。
- 每轮加载 latest snapshot，运行后保存新 snapshot。
- 明确当前轮是继续、修改、重置、新建目标还是切换目标。

### Phase B：Agent Working Memory

- 增加 `run_id` / `round_id` / `revision_id`。
- 给 AgentOutput、Proposal、RevisionTask 增加归属字段。
- 增加 context trace。
- 用 RevisionAttemptMemory 替代当前较粗的 revision signature 去重。

### Phase C：多 Agent 协作记忆

- 增加 BudgetCoordinationState。
- 增加候选池记忆 CandidatePoolMemory。
- 增加 FallbackMemory。
- 将预算修订从固定比例升级为全局协调。

### Phase D：质量增强

- 继续清理 adapter 边界，将剩余业务规则移回 planner / requirement 层。
- 增强没有坐标、没有酒店锚点、地图 API 结果为空时的 fallback 规划质量。
- 用多组 benchmark 请求压测真实链路质量。

## 当前目标完成标准

当前目标满足以下条件即可结束：

- Roadmap 明确记录已完成、暂停和后置范围。
- 核心 LangGraph 测试通过。
- 当前阶段改动完成一次 checkpoint commit。
- Qodor benchmark / ReAct 实验文件保持原样，不纳入本阶段提交。

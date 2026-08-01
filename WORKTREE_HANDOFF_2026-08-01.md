# LangGraph Travel Planner V3 Worktree 交接说明

更新日期：2026-08-01

Worktree：`F:\yolo\multi-agent-travel-planner-preference-v3`

分支：`codex/preference-memory-v3`

当前 HEAD：`1fe0e7f feat(langgraph): add durable preference memory`

> 本文档用于在新的 Codex 对话中继续开发。新对话应以本 worktree 的当前文件和 Git 状态为准，不要回到主 worktree，也不要混用旧版 `python/agents` 的 State。

## 1. 当前Git状态

当前HEAD已经提交了PostgreSQL Checkpointer、PostgreSQL长期偏好、Redis缓存、Outbox和生产运行接入。

HEAD之后还有一批**尚未提交**的酒店、机票、行程Context Compiler及偏好注册表改动。开始新工作前建议先审查并提交这批变更。

当前未提交范围：

- 新增统一偏好注册表：`python/langgraph_travel/preferences/registry.py`
- 新增领域Context Compiler：`python/langgraph_travel/state/context_compiler.py`
- 酒店、机票、行程Runner改为接收专用Context
- 机票舱位查询参数和偏好精排
- 行程室内/户外、步行、步行耐受度和紧凑路线执行逻辑
- 酒店、机票、行程Context及注册表测试

不要在新对话中假设这些改动已经提交；首先运行：

```powershell
cd F:\yolo\multi-agent-travel-planner-preference-v3
git status --short --branch
git diff --check
```

## 2. 已完成的基础架构

### 2.1 原生LangGraph工作流

当前目标实现位于`python/langgraph_travel`，核心State为TypedDict形式的`TravelGraphState`。不要与旧版`python/models/schemas.py::TravelPlanState`混用。

根图已经具备：

- `query`、`full_plan`、`revise`、`clarify`意图
- `poi_first`和`flight_first`两条全量规划支路
- 定向Revision子图
- Critic子图和最大Revision轮次保护
- Clarify/等待用户恢复链路
- PostgreSQL Checkpointer生产构建入口

### 2.2 State职责

当前全局State主要包含：

```text
meta
conversation
request
requirements
preference_memory
control
flight / hotel / itinerary
plan
review
response
events
```

重要边界：

- `request`：本轮原话、解析结果、意图和增量Patch。
- `requirements`：本轮需求、历史需求与长期偏好合并后的当前有效需求。
- 业务Context：从全局State派生的临时只读视图，不是第二份事实源。
- Domain State Patch：业务Agent允许写回根图的有限结果。
- Checkpoint：保存单个thread的执行状态，不是跨thread长期偏好事实源。

### 2.3 PostgreSQL与Redis长期偏好

已实现：

- `preference_evidence`：追加式证据账本
- `long_term_preferences`：候选/激活/拒绝状态
- `preference_profiles`：用户Profile版本
- `preference_outbox`：可靠Redis刷新事件
- PostgreSQL作为事实源
- Redis作为可丢弃、可重建的版本化读缓存
- 明确长期表达立即激活
- 多次提及先进入Candidate，达到阈值后激活
- 当前轮需求覆盖长期偏好，但不删除长期Profile
- 未注册的领域偏好可以保留证据，但不能进入真实业务查询

当前Docker中运行了：

```text
container: travel-planner-redis
image: redis:7.4-alpine
port: 6379
```

该容器只适合本地开发，目前没有认证、持久卷和高可用配置。

## 3. 已完成的Context Compiler

文件：`python/langgraph_travel/state/context_compiler.py`

### 3.1 HotelContext

酒店节点读取全局State，但Hotel Agent只收到：

- 目的地、入住/退房日期、晚数、人数、预算和币种
- `hotel_preference`
- `hotel_requirement`
- 酒店偏好来源与Profile快照版本
- 当前Revision Task
- 当前执行Phase

不会收到完整航班、行程、Review或Conversation State。

### 3.2 FlightContext

Flight Agent只收到：

- 出发地、目的地、往返日期、人数、预算和币种
- `flight_preference`
- `flight_requirement`
- 机票偏好来源与Profile快照版本
- Revision Task和Phase

不会收到酒店或行程候选池。

### 3.3 ItineraryContext

Itinerary Agent收到：

- 目的地、日期、天数、人数、预算、币种和节奏
- 行程兴趣、节奏、Avoid、紧凑路线及结构化`itinerary_requirement`
- **仅选中的**航班候选，用于读取抵达时间和返程时间
- **仅选中的**酒店及区域/坐标锚点
- 行程偏好来源、Profile版本、Revision Task和Phase

不会复制完整航班/酒店候选池、Provider原始响应或Rejected候选。

Draft阶段允许航班与酒店依赖为空；Finalize和Revision阶段会读取已经选中的依赖结果。

## 4. 已完成的长期偏好注册表

文件：`python/langgraph_travel/preferences/registry.py`

注册项声明：

- Canonical Key
- Domain
- Value Kind
- Allowed Values
- 是否允许多值竞争
- Consumers
- 精确Injection Target
- Merge Strategy

LLM Turn Interpreter会把三个领域注册表写入Prompt，要求输出标准Key和标准值。非法类型、非法枚举值和未注册的领域Key不会进入真实执行参数。

### 4.1 酒店偏好

已注册：

```text
hotel.brand
hotel.area
hotel.star_rating
hotel.type
hotel.bed_type
hotel.amenities
hotel.quiet
hotel.safe_at_night
hotel.subway_access
hotel.new_hotel
hotel.avoid_remote_area
hotel.review_keywords
hotel.negative_review_avoid
```

品牌偏好会进入API关键词和品牌匹配；安静、地铁、新酒店等进入精排。

### 4.2 机票偏好

已注册：

```text
flight.airline
flight.cabin_class
flight.departure_time_window
flight.return_time_window
flight.avoid_red_eye
flight.prefer_direct
```

执行效果：

- `cabin_class`进入真实航班Provider查询参数。
- 航空公司、直飞、红眼航班和去返程时段进入候选评分。
- 当前实现仍是软偏好；“必须直飞”等不可违反条件应进入本轮硬约束，而不是长期偏好。

### 4.3 行程偏好

已注册：

```text
itinerary.interests
itinerary.pace
itinerary.avoid
itinerary.environment
itinerary.mobility_mode
itinerary.walking_tolerance
itinerary.compact_route
```

执行效果：

- `interests`进入POI查询与候选评分。
- `pace`控制每天活动数量。
- `avoid`过滤不希望出现的活动。
- `environment=indoor/outdoor`扩展室内或户外检索主题。
- `mobility_mode=walking`增加城市漫步主题并启用紧凑路线。
- `walking_tolerance=low`切换轻松节奏，避免长距离步行和跨区折返。
- `compact_route`增强地理距离惩罚。

## 5. 当前测试证据

### 5.1 Context、注册表和行程针对性测试

```powershell
$env:PYTHONPATH='python'
python -m pytest -q `
  python/tests/test_itinerary_context_compiler_v3.py `
  python/tests/test_itinerary_preference_registry.py `
  python/tests/test_itinerary_preference_execution.py `
  python/tests/test_preference_service.py `
  python/tests/test_turn_interpreter_integration.py `
  python/tests/test_langgraph_workflow_framework.py
```

结果：`24 passed`

### 5.2 核心LangGraph回归

排除旧版`python/agents`测试和真实外部依赖测试：

```powershell
python -m pytest -q python/tests `
  --ignore=python/tests/test_agents.py `
  --ignore=python/tests/test_postgres_checkpointer_integration.py `
  --ignore=python/tests/test_preference_postgres_integration.py `
  --ignore=python/tests/test_preference_redis_postgres_integration.py
```

结果：`114 passed`

### 5.3 PostgreSQL/Redis真实集成

```powershell
python -m pytest -q `
  python/tests/test_postgres_checkpointer_integration.py `
  python/tests/test_preference_postgres_integration.py `
  python/tests/test_preference_redis_postgres_integration.py
```

结果：`4 passed`

### 5.4 已知测试边界

旧版`python/tests/test_agents.py`依赖实时机票/酒店数据。本轮之前运行时有3项因为Provider返回空结果失败，不属于当前LangGraph V3 Context/Memory改动。不要用这3项旧版失败否定新工作流回归结果，但后续应将旧版测试和新版测试目录彻底隔离。

## 6. 尚未解决的问题

### P0：当前改动尚未提交

酒店、机票、行程Context和注册表仍在Working Tree。新对话第一步应审查diff、补跑测试，然后提交一个独立Commit。

### P0：Requirement仍是宽松Dict

当前`constraints/preferences/effective_preferences`仍主要是`dict[str, Any]`：

- 没有稳定Requirement ID
- 没有统一的`relaxable`及降级选项
- Request解析字段与Requirements中存在一定重复
- Critic/Clarify无法始终精确引用一条具体需求

不要立刻大爆炸式重构。建议先从会被Critic降级的复杂约束开始引入Requirement ID。

### P0：Native Workflow Critic仍偏框架级

`domestic_runners()`目前仍使用`default_critic`作为Native Workflow的Critic。旧版`CriticAgent`具备更多时间、酒店可信度、预算和路线校验，但尚未完整迁移为专用`CriticContext`。

这是三个业务Context完成后的最自然下一步。

### P1：Itinerary Draft还不是真正的候选池/区域聚类

当前Itinerary Agent会直接生成按天行程。讨论中的目标设计是：

```text
Itinerary Draft
  -> 联网/Provider检索POI候选池
  -> 区域聚类
  -> 建议住宿锚点

Flight + Hotel确定
  -> Itinerary Finalize
  -> 按实际抵返时间生成最终日程
```

当前Context已经支持这种演进，但Draft输出结构尚未改成`poi_candidates + area_clusters + hotel_anchor_recommendations`。

### P1：航班时间价值与预算区间尚未建模

当前机票精排考虑价格、时段、耗时、经停和长期偏好，但尚未解决：

- 用户通常只给低/中/高预算区间，不给精确预算
- 机票更贵但能多保留半天游玩时间时如何权衡
- 旺季允许机票突破默认预算比例的范围
- 机票预算如何在酒店和行程成本未知时预留

可行方向是引入`BudgetEnvelope`，输出`target/min/max/flexibility`，而不是一个固定机票预算值。

### P1：方案组装仍没有跨领域联合效用函数

当前不建议立刻把方案组装完全改成LLM。可先采用Trade-off：

- 业务Agent负责检索和领域内排序
- 确定性代码负责价格、时间和可行性计算
- LLM只解释模糊偏好及接近分数下的权衡
- Critic验证最终组合

后续可以给方案组装增加联合评分，但要避免LLM直接忽略硬约束。

### P1：LLM真实提取质量尚未系统验证

Turn Interpreter已经接入注册表，但还需要真实模型评测：

- 中文表达是否稳定输出Canonical Key
- “公务舱”能否归一化为`business`
- “上午走、傍晚回”能否区分去返程窗口
- “因为会议住希尔顿”能否判为本轮约束而非长期偏好
- 室内、步行、少走路能否输出正确行程Key

当前非法值会被安全拒绝，但拒绝过多会导致偏好无法生效。应增加Alias/Normalizer层，而不是放宽注册表。

### P2：同步执行与并发

Provider和业务Runner目前主要为同步调用。少并发可运行，但要支持约100个并发用户，需要：

- 异步Provider Client
- 有界连接池
- 超时、重试、熔断和Bulkhead
- 请求级限流
- 后台Preference Worker
- 避免在Web进程中执行阻塞式长任务

### P2：Redis仍是本地开发配置

当前Docker Redis：

- 无密码/TLS
- 无持久卷
- 无Sentinel/Cluster
- 无容量和淘汰策略验证

生产环境至少需要认证、网络隔离、连接池、TTL/内存策略和监控。

### P2：前端尚未完成记忆透明化

后端协议稳定后再做前端，第一版建议展示：

- 本轮使用了哪些长期偏好
- 偏好来源、Scope、置信度和更新时间
- 哪些偏好被本轮需求压制
- 用户停用、删除或纠正偏好
- Candidate与Active的区别

## 7. 推荐后续顺序

1. 审查并提交当前Context/Registry变更。
2. 新增`CriticContext`，让Native Workflow接入真实Critic能力。
3. 为可冲突、可降级约束增加Requirement ID和`relaxable`。
4. 将Itinerary Draft改造成POI候选池、区域聚类和住宿锚点输出。
5. 引入预算区间与机票时间价值的确定性评分。
6. 再评估是否需要LLM方案组装者。
7. 完成长期偏好透明化前端。
8. 最后进行异步、高并发和生产Redis改造。

## 8. 新对话建议开场Prompt

```text
请在 F:\yolo\multi-agent-travel-planner-preference-v3 worktree 和
codex/preference-memory-v3 分支继续开发。先阅读
WORKTREE_HANDOFF_2026-08-01.md，并以当前文件和Git状态为事实源。

先审查并提交尚未提交的HotelContext、FlightContext、ItineraryContext和
三领域长期偏好注册表改动，然后实现CriticContext并让Native Workflow
接入领域级Critic。不要修改主worktree，不要混用旧版python/agents State。
```

## 9. 关键文件索引

```text
python/langgraph_travel/state/contracts.py
python/langgraph_travel/state/factory.py
python/langgraph_travel/state/context_compiler.py
python/langgraph_travel/workflow/orchestration.py
python/langgraph_travel/workflow/runners.py
python/langgraph_travel/workflow/subgraphs.py
python/langgraph_travel/workflow/production.py
python/langgraph_travel/preferences/registry.py
python/langgraph_travel/preferences/service.py
python/langgraph_travel/preferences/interpreter.py
python/langgraph_travel/preferences/repository.py
python/langgraph_travel/preferences/cache.py
python/langgraph_travel/agents/flight_agent.py
python/langgraph_travel/agents/hotel_agent.py
python/langgraph_travel/agents/itinerary_agent.py
python/langgraph_travel/scoring/flight.py
python/langgraph_travel/planner/itinerary.py
python/langgraph_travel/agents/critic_agent.py
```

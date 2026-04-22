# Multi-Agent Travel Planner

一个面向国内游场景的多 Agent 智能行程规划项目。当前主维护版本为 `python/`，已接入实时机酒、地图、天气与 LLM 能力，并统一收口到 MCP 工具层。

## 项目亮点

- 7 个核心 Agent：偏好、目的地、天气、航班、酒店、活动、预算
- 三层编排架构：`Pipeline + 并行执行 + 预算循环`
- 全链路 MCP 化：前端、API、Agent 主链路统一通过 MCP 调用外部能力
- 实时数据接入：
  - `Qwen`：偏好理解、行程组织
  - `FlyAI`：机票 / 酒店实时查询
  - `高德`：POI、地理编码、路线规划
  - `Open-Meteo`：天气数据
- 支持时间联动、地理联动、天气联动与预算自动降级

## 技术栈

- Python
- FastAPI
- Streamlit
- Pydantic v2
- asyncio
- MCP
- Qwen
- FlyAI
- AMap Web Service API
- Open-Meteo

## 当前目录说明

当前仓库包含多语言版本，但主维护版本是 `python/`：

- `python/`：主版本，包含前端、API、Agent、MCP、测试
- `java/`：历史 Java 版本
- `golang/`：历史 Go 版本
- `docs/`：项目说明、面试资料、设计文档

如果你是第一次运行，建议直接从 `python/` 开始。

## 架构概览

### Agent 层

- `PreferenceAgent`：解析用户偏好与补充说明
- `DestinationAgent`：选择或确认目的地
- `WeatherAgent`：获取天气并标记是否适合室内活动
- `FlightAgent`：查询往返航班
- `HotelAgent`：查询酒店并做品牌 / 区域 / 星级偏好匹配
- `ActivityAgent`：结合天气、地理位置、酒店锚点规划行程
- `BudgetAgent`：核算预算并触发自动调整

### 编排层

- `Pipeline`：整体执行顺序
- `ParallelExecutor`：航班 / 酒店 / 活动并行执行
- `BudgetLoopController`：预算检查与最多 3 轮自动调整

### MCP 层

当前项目不是“只有一个 MCP Server”，而是统一成了共享 MCP 架构：

- [python/mcp_registry.py](python/mcp_registry.py)：统一工具注册中心
- [python/mcp_client.py](python/mcp_client.py)：应用内调用入口
- [python/mcp_server.py](python/mcp_server.py)：给外部 MCP 客户端使用的 `stdio` server

应用主链路现在是：

`Streamlit / FastAPI / Agents -> mcp_client -> mcp_registry -> provider tools -> 外部 API`

## 快速开始

### 1. 环境要求

- Python 3.10+
- Windows PowerShell 或其他可运行 Python 的终端

### 2. 安装依赖

```powershell
cd F:\yolo\multi-agent-travel-planner-main\python
pip install -r requirements.txt
```

### 3. 配置环境变量

先复制配置模板：

```powershell
cd F:\yolo\multi-agent-travel-planner-main\python
copy .env.example .env
```

然后编辑 `python/.env`，至少配置以下项目：

```env
LLM_PROVIDER=qwen
LLM_API_KEY=你的_Qwen_Key
LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
LLM_MODEL=qwen-plus

MAPS_PROVIDER=amap
AMAP_API_KEY=你的高德_Key

FLIGHT_PROVIDER=flyai
HOTEL_PROVIDER=flyai
FLYAI_API_KEY=你的_FlyAI_Key
FLYAI_BASE_URL=https://flyai.open.fliggy.com
FLYAI_MCP_PATH=/mcp
FLYAI_TTID=ai2c(sk.clawhub)
FLYAI_SIGN_SECRET=你的_FlyAI_Sign_Secret

WEATHER_PROVIDER=open_meteo
ALLOW_MOCK_FALLBACK=false
```

说明：

- `.env` 已被 `.gitignore` 忽略，不会默认提交到 GitHub
- 如果你缺少某个 provider 的真实 key，可以临时把 `ALLOW_MOCK_FALLBACK=true`

### 4. 启动前端

#### 方式 A：直接运行

```powershell
cd F:\yolo\multi-agent-travel-planner-main\python
python -m streamlit run ui\streamlit_app.py
```

启动后访问：

- [http://localhost:8501](http://localhost:8501)

#### 方式 B：双击启动脚本

- `start_frontend.bat`：仅启动前端
- `start_frontend_and_mcp.bat`：启动前端 + MCP 调试窗口

### 5. 启动 FastAPI

```powershell
cd F:\yolo\multi-agent-travel-planner-main\python
python -m api.app
```

默认地址：

- [http://localhost:8000/api/health](http://localhost:8000/api/health)

### 6. 启动本地 MCP Server

如果你要接 Cursor / Codex / 其他支持 MCP 的客户端，可以直接使用：

```powershell
cd F:\yolo\multi-agent-travel-planner-main\python
python mcp_server.py
```

它是 `stdio` 模式，不是浏览器 HTTP 服务。

客户端配置示例：

```json
{
  "mcpServers": {
    "travel-planner": {
      "command": "python",
      "args": [
        "F:\\yolo\\multi-agent-travel-planner-main\\python\\mcp_server.py"
      ]
    }
  }
}
```

### 7. 运行测试

```powershell
cd F:\yolo\multi-agent-travel-planner-main\python
python -m pytest tests -v
```

## 关键文件

- [python/ui/streamlit_app.py](python/ui/streamlit_app.py)：Streamlit 前端
- [python/api/app.py](python/api/app.py)：FastAPI 服务
- [python/orchestrator/pipeline.py](python/orchestrator/pipeline.py)：主流程编排
- [python/orchestrator/parallel.py](python/orchestrator/parallel.py)：并行执行器
- [python/orchestrator/budget_loop.py](python/orchestrator/budget_loop.py)：预算循环
- [python/mcp_registry.py](python/mcp_registry.py)：共享 MCP 工具注册
- [python/mcp_client.py](python/mcp_client.py)：应用内 MCP 调用入口
- [python/mcp_server.py](python/mcp_server.py)：外部 MCP Server

## 运行说明

当前版本以“国内游”作为默认目标场景，行程规划优先基于以下真实能力：

- 航班：FlyAI
- 酒店：FlyAI
- 地图 / POI / 路线：高德
- 天气：Open-Meteo
- 行程组织：Qwen

如果上游实时数据不完整，系统会进入分级降级模式，而不是直接报错退出。

## 上传到 GitHub 前的注意事项

- 不要提交 `python/.env`
- 不要提交任何真实 API Key、Token、Secret
- 建议上传前先检查：

```powershell
git status
git check-ignore -v python\.env
```

## License

仅供学习、演示与个人项目使用。

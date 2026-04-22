# Python Runtime

这是当前主维护版本，包含：

- Streamlit 前端
- FastAPI 接口
- 7-Agent 行程规划主链路
- MCP Registry / MCP Client / MCP Server
- 实时 provider 接入：Qwen、FlyAI、高德、Open-Meteo

## 快速开始

```powershell
cd F:\yolo\multi-agent-travel-planner-main\python
pip install -r requirements.txt
copy .env.example .env
python -m streamlit run ui\streamlit_app.py
```

前端默认地址：

- [http://localhost:8501](http://localhost:8501)

## 常用命令

### 启动前端

```powershell
python -m streamlit run ui\streamlit_app.py
```

### 启动 API

```powershell
python -m api.app
```

### 启动 MCP Server

```powershell
python mcp_server.py
```

### 运行测试

```powershell
python -m pytest tests -v
```

## 配置项

请参考：

- [./.env.example](./.env.example)
- [./config/settings.py](./config/settings.py)

建议至少配置：

- `LLM_API_KEY`
- `AMAP_API_KEY`
- `FLYAI_API_KEY`
- `FLYAI_SIGN_SECRET`

## 说明

更完整的项目说明、架构、运行方式和 MCP 配置示例，请查看仓库根目录的 [../README.md](../README.md)。

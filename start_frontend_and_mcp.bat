@echo off
setlocal

cd /d "%~dp0python"

echo Starting MCP server in a new terminal...
start "travel-planner-mcp" cmd /k "cd /d %cd% && python mcp_server.py"

echo Starting Streamlit frontend in a new terminal...
start "travel-planner-ui" cmd /k "cd /d %cd% && python -m streamlit run ui\streamlit_app.py"

echo UI:  http://localhost:8501
echo MCP: stdio server started in a separate terminal for debugging
echo Note: for real MCP clients like Codex/Cursor, the client usually launches mcp_server.py itself.

endlocal

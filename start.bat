@echo off
cd /d "%~dp0"
start "Ollama" ollama serve
start "ORAG" cmd /c "venv\Scripts\activate && python app.py"
start http://127.0.0.1:7860

@echo off
cd /d "%~dp0"
.venv\Scripts\python gerar_lista.py
start "" http://localhost:8765/partitura.html
.venv\Scripts\python -m http.server 8765

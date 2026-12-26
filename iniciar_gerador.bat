@echo off
setlocal
REM Inicia o gerador web local (Mega-Sena/Virada) no WSL e abre o navegador.
REM Uso: duplo clique neste arquivo.

set "REPO=/mnt/c/Users/Matheus Pinheiro/OneDrive - Am Tech/?rea de Trabalho/Mega da virada LSTM"
set "VENV=/home/matheus_pinheiro/.venvs/mega-virada-gpu"
set "URL=http://127.0.0.1:8765"

echo Iniciando gerador web local...
start "" wsl.exe -d Ubuntu -- bash -lc "cd '%REPO%' && source '%VENV%/bin/activate' && export PYTHONPATH='%REPO%/src' && python scripts/web_generate.py"

REM aguarda servidor subir
timeout /t 4 /nobreak >nul
start "" "%URL%"

echo.
echo Se o navegador nao abriu, acesse: %URL%
echo Para parar, feche a janela do WSL/servidor.
pause

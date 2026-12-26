@echo off
setlocal
REM Inicia o gerador web local (Mega-Sena/Virada) no WSL e abre o navegador.

echo Iniciando gerador web local...
start "GeradorMegaVirada" wsl.exe -d Ubuntu -- bash -lc "cd '/mnt/c/Users/Matheus Pinheiro/OneDrive - Am Tech/?rea de Trabalho/Mega da virada LSTM' && source /home/matheus_pinheiro/.venvs/mega-virada-gpu/bin/activate && export PYTHONPATH='/mnt/c/Users/Matheus Pinheiro/OneDrive - Am Tech/?rea de Trabalho/Mega da virada LSTM/src' && python scripts/web_generate.py"

timeout /t 5 /nobreak >nul
start "" "http://127.0.0.1:8765"

echo.
echo Se o navegador nao abriu, acesse: http://127.0.0.1:8765
echo Para parar, feche a janela "GeradorMegaVirada".
pause

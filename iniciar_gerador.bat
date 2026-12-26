@echo off
setlocal EnableDelayedExpansion

set "URL=http://127.0.0.1:8765"
set "REPO_SH=/mnt/c/Users/Matheus Pinheiro/OneDrive - Am Tech/?rea de Trabalho/Mega da virada LSTM/scripts/start_web_wsl.sh"

echo ==============================================
echo  Gerador Mega da Virada - inicializacao
echo ==============================================
echo.

powershell -NoProfile -Command "try { =Invoke-WebRequest -UseBasicParsing -Uri '%URL%/' -TimeoutSec 2; if(.StatusCode -eq 200){exit 0}else{exit 1} } catch { exit 1 }" >nul 2>&1
if %errorlevel%==0 (
  echo Servidor ja esta ativo em %URL%
  start "" "%URL%"
  exit /b 0
)

powershell -NoProfile -Command "=Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue; if(){exit 0}else{exit 1}" >nul 2>&1
if %errorlevel%==0 (
  echo Porta 8765 ja esta em uso. Tentando abrir %URL% ...
  start "" "%URL%"
  exit /b 0
)

echo Preparando launcher...
wsl.exe -d Ubuntu -- bash -c "cp '%REPO_SH%' ~/start_web_wsl.sh && sed -i 's/\r$//' ~/start_web_wsl.sh" >nul 2>&1

echo Iniciando servidor no WSL (janela "GeradorMegaVirada")...
start "GeradorMegaVirada" cmd /k wsl.exe -d Ubuntu -- bash /home/matheus_pinheiro/start_web_wsl.sh

echo Aguardando resposta HTTP no Windows (ate 90s)...
set /a COUNT=0
:waitloop
powershell -NoProfile -Command "try { =Invoke-WebRequest -UseBasicParsing -Uri '%URL%/' -TimeoutSec 2; if(.StatusCode -eq 200){exit 0}else{exit 1} } catch { exit 1 }" >nul 2>&1
if %errorlevel%==0 goto ready
set /a COUNT+=1
if !COUNT! GEQ 90 goto notready
ping -n 2 127.0.0.1 >nul 2>&1
goto waitloop

:ready
echo.
echo Servidor pronto (HTTP 200 no Windows): %URL%
start "" "%URL%"
echo Navegador aberto. Para parar, feche a janela "GeradorMegaVirada".
exit /b 0

:notready
echo.
echo [ERRO] Servidor nao respondeu em %URL% dentro de 90s.
echo Veja a janela "GeradorMegaVirada" e o log WSL:
echo   ~/mega_virada_lstm_saida/gerador_web.log
echo.
echo Diagnostico:
powershell -NoProfile -Command "Test-NetConnection 127.0.0.1 -Port 8765 | Select-Object ComputerName,RemotePort,TcpTestSucceeded | Format-List"
echo.
pause
exit /b 1

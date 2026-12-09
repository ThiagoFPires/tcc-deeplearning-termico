@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo TCC - Correcoes solicitadas pela banca
echo ============================================================
echo.
echo Etapa 1 de 2: validacao cruzada sem pacientes do teste
echo.

python validacao_cruzada_sem_teste.py
if errorlevel 1 goto erro

echo.
echo Etapa 2 de 2: benchmark de latencia
echo.

python benchmark_latencia.py
if errorlevel 1 goto erro

echo.
echo ============================================================
echo Execucao concluida.
echo Envie os arquivos da pasta relatorios_correcao_banca.
echo ============================================================
pause
exit /b 0

:erro
echo.
echo ============================================================
echo Ocorreu um erro. Copie a mensagem exibida acima.
echo ============================================================
pause
exit /b 1

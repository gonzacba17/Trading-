@echo off
color 0A
echo ============================================================
echo      Quantitative Sports Betting System (Q-SBS)
echo                 DAILY ROUTINE SCRIPT
echo ============================================================
echo.

echo [1/4] Liquidando apuestas pendientes de dias anteriores...
echo ------------------------------------------------------------
python -m sports_betting.run --settle-pending
echo.

echo [2/4] Ejecutando escaneo diario (Proximos 5 dias)...
echo ------------------------------------------------------------
python -m sports_betting.run --daily --days-ahead 5 --paper-trade
echo.

echo [3/4] Actualizando Dashboard HTML de rendimiento...
echo ------------------------------------------------------------
python -m sports_betting.run --dashboard
echo.

echo [4/4] Resumen de Performance Historico...
echo ------------------------------------------------------------
python -m sports_betting.run --performance
echo.

echo ============================================================
echo  Rutina Completada. 
echo  - Revisa la carpeta 'bets/' para ver el reporte detallado en Markdown.
echo  - Revisa 'sports_betting/dashboards/output/' para ver el HTML.
echo ============================================================
pause

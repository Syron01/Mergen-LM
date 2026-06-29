@echo off
title MERGEN-1B CONTROL CENTER
color 0B

:menu
cls
echo =======================================================
echo.
echo    M E R G E N - 1 B   C O N T R O L   C E N T E R
echo.
echo =======================================================
echo.
echo   [ ATTENTION-FOCUSED TEST CENTER ]
echo.
echo   [1] Install Required Libraries
echo   [2] Run System Test (Mini Train ^& Generate)
echo   [4] Live Chat Mode (Local Terminal)
echo   [5] Start Discord Bot Mode (Online)
echo   [0] Exit
echo.
set /p secim="Select an option (1/2/4/5/0): "

if "%secim%"=="1" goto kur
if "%secim%"=="2" goto test
if "%secim%"=="4" goto chat
if "%secim%"=="5" goto discord
if "%secim%"=="0" goto exit

:kur
color 0D
cls
echo.
echo ==========================================
echo    INSTALLING LIBRARIES... PLEASE WAIT
echo ==========================================
echo.
pip install -r requirements.txt
color 0A
echo.
echo ==========================================
echo    INSTALLATION COMPLETE!
echo ==========================================
pause
color 0B
goto menu

:test
color 0E
cls
echo.
echo ==========================================
echo    MERGEN ENGINE IS STARTING...
echo ==========================================
echo.
python main.py
color 0A
echo.
echo ==========================================
echo    TEST COMPLETED SUCCESSFULLY!
echo ==========================================
pause
color 0B
goto menu

:chat
color 0D
cls
echo.
echo ==========================================
echo    INITIALIZING MERGEN CHAT INTERFACE...
echo ==========================================
echo.
python main.py --chat
color 0B
goto menu

:discord
color 0D
cls
echo.
echo ==========================================
echo    INITIALIZING DISCORD BOT CONNECTION...
echo ==========================================
echo.
python discord_bot.py
color 0B
pause
goto menu

:exit
exit

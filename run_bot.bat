@echo off
REM Запуск бота «mon1k beats» в Windows (двойной клик по файлу)
setlocal
set "PATH=%~dp0;%PATH%"
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python не найден в PATH. Установите Python 3.10+ и ffmpeg, затем запустите ещё раз.
    pause
    exit /b 1
)

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo ffmpeg не найден в PATH. Скачайте с https://ffmpeg.org и добавьте в PATH.
    pause
    exit /b 1
)

if not exist .env (
    echo Файл .env не найден. Скопируйте .env.example в .env и вставьте BOT_TOKEN.
    pause
    exit /b 1
)

REM Запуск в том же окне — не закрывайте его
python bot.py
pause


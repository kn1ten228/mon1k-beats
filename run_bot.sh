#!/usr/bin/env bash
# Запуск бота «mon1k beats» в Linux
set -e
cd "$(dirname "$0")"

if [ ! -f .env ]; then
    echo "Файл .env не найден. Скопируйте .env.example в .env и вставьте BOT_TOKEN."
    exit 1
fi

exec python3 bot.py


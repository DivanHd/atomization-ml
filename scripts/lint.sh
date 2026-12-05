#!/usr/bin/env bash
set -euo pipefail

echo "=============================================="
echo "Запуск ruff для проверки кода"
echo "=============================================="

# Проверка кода
uv run ruff check src/ tests/

# Форматирование
uv run ruff format src/ tests/ --check

echo "[OK] Проверка кода завершена"

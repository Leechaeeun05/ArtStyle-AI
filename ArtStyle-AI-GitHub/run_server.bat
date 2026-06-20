@echo off
cd /d "%~dp0"
if not exist ".env" copy .env.example .env
venv\Scripts\python.exe manage.py runserver
pause

@echo off
rem Run the app without activating the venv.
rem Paths are relative to this file, so it works from any folder and with non-ASCII paths.
"%~dp0.venv\Scripts\python.exe" "%~dp0main.py" %*

@echo off
REM Startup script for SHL GenAI Recommender (Windows)
REM This script activates the virtual environment and starts the FastAPI server

echo ===================================
echo SHL GenAI Recommender
echo ===================================
echo.

REM Check if virtual environment exists
if not exist venv\ (
    echo ERROR: Virtual environment not found!
    echo Please run: python -m venv venv
    echo Then: pip install -r requirements.txt
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Check if catalog exists
if not exist data\raw\shl_catalog.csv (
    echo WARNING: Catalog not found!
    echo Building index will auto-generate sample catalog...
    echo.
)

REM Check if FAISS index exists
if not exist data\processed\faiss.index (
    echo WARNING: FAISS index not found!
    echo Building index (this may take a few minutes)...
    python scripts\build_index.py
    echo.
)

REM Start the FastAPI server
echo Starting FastAPI server...
echo.
echo Server will be available at:
echo - http://localhost:8000
echo - API Docs: http://localhost:8000/docs
echo.
python app\main.py

REM Deactivate on exit
deactivate

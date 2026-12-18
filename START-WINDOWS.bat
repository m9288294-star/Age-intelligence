@echo off
cd /d "%~dp0"
setlocal
set "MODEL_PATH=%~dp0models\mivolo-tuned.onnx"
set "AGE_IMAGE_MODE=face"
set "OPENBLAS_NUM_THREADS=1"
echo Starting the age estimator at http://127.0.0.1:8000/
echo Keep this window open while using the application.
if exist ".demo\Scripts\python.exe" (
    ".demo\Scripts\python.exe" -m uvicorn app:app --host 127.0.0.1 --port 8000
) else (
    py -3.14 -m uvicorn app:app --host 127.0.0.1 --port 8000
)
pause

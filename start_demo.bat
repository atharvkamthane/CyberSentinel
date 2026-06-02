@echo off
REM Project summary: Launches the full local CyberSentinel demo stack (Blue API,
REM dashboard server, and Red replay streams) in separate terminals.
echo Starting CyberSentinel Demo...

cd /d "%~dp0"
set PYTHON_EXE=.\.venv_local\Scripts\python.exe
if not exist "%PYTHON_EXE%" set PYTHON_EXE=python

echo Starting Blue Team Server...
start "Blue Team Server" %PYTHON_EXE% blue_server.py --model-dir artifacts --host 127.0.0.1 --port 8000

echo Starting Dashboard Server...
cd dashboard
start "Dashboard" ..\%PYTHON_EXE% -m http.server 8080
cd ..

echo Waiting for Blue Team Server to initialize (10s)...
timeout /t 10 /nobreak >nul

echo Starting Red Team Benign Stream...
start "Red Team Benign" %PYTHON_EXE% red_replay.py --csv "Monday-WorkingHours.pcap_ISCX.csv" --label BENIGN --scenario-id benign --nrows 5000 --rate 20

echo Starting Red Team Attack Stream...
start "Red Team Attack" %PYTHON_EXE% red_replay.py --csv "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv" --label DDoS --scenario-id ddos --nrows 1000 --rate 5

echo Opening Dashboard in browser...
timeout /t 2 >nul
start http://127.0.0.1:8080

echo All systems launched successfully!

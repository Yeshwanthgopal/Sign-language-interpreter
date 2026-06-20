@echo off
echo Starting ASL Sign Language Interpreter...

echo Starting Local Python Backend...
cd backend
start cmd /k "uv run uvicorn server:socket_app --host 127.0.0.1 --port 8000"
cd ..

echo Starting React Frontend...
cd frontend
start cmd /k "npm run dev"

echo Both servers are starting in separate windows. You can close this window.
exit

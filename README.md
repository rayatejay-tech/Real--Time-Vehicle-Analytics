# Real-Time Vehicle Analytics Pipeline

Vehicle detection and tracking with YOLO11n and ByteTrack, vehicle-color estimation, line-crossing counts, PostgreSQL event storage, a FastAPI backend, and a React dashboard.

## Architecture

```text
traffic.mp4 / camera
        |
        v
   FFmpeg -> MediaMTX (RTSP) -> OpenCV + YOLO11n + ByteTrack
                                      |
                         color estimation + line counting
                                      |
                                      v
                              PostgreSQL
                                      |
                                      v
                       FastAPI -> React dashboard
```

## Requirements

- Windows PowerShell
- Python 3.13 or newer
- Node.js and npm
- PostgreSQL
- FFmpeg available on `PATH`
- MediaMTX Windows executable at `mediamtx\mediamtx.exe`
- YOLO weights file `yolo11n.pt` in the project root (Ultralytics can download it on first use if needed)

## Setup

Run commands from the project root.

### 1. Configure PostgreSQL

Copy the example environment file if `.env` does not already exist, then set the credentials for your local PostgreSQL installation:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD`. Do not commit `.env`.

Create the database and apply its schema:

```powershell
psql -U postgres -d postgres -c "CREATE DATABASE vehicle_analytics;"
psql -U postgres -d vehicle_analytics -f database\schema.sql
```

If you use a different PostgreSQL user, replace `postgres` in the commands above. The database name must match `POSTGRES_DB` in `.env`.

### 2. Install Python dependencies

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r computer_vision\requirements.txt
.\.venv\Scripts\python.exe -m pip install fastapi uvicorn
```

If you use a newer Python version, replace `-3.13` with that installed version.

Check database connectivity:

```powershell
.\.venv\Scripts\python.exe computer_vision\db_writer.py --check
```

### 3. Install frontend dependencies

```powershell
Set-Location frontend
npm install
Set-Location ..
```

## Run the full project

Start each component in a separate PowerShell terminal, in this order. Keep the terminals open while using the app.

1. **MediaMTX** (project root):

   ```powershell
   .\mediamtx\mediamtx.exe
   ```

2. **FastAPI backend** (project root):

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
   ```

3. **React dashboard**:

   ```powershell
   Set-Location frontend
   npm run dev -- --host 127.0.0.1
   ```

   Open <http://127.0.0.1:5173>.

4. **Publish the sample video to RTSP** (project root):

   ```powershell
   ffmpeg -re -stream_loop -1 -i traffic.mp4 -an -c:v libx264 -preset veryfast -tune zerolatency -pix_fmt yuv420p -g 25 -f rtsp rtsp://127.0.0.1:8554/traffic
   ```

5. **Start live analytics** (project root):

   ```powershell
   .\.venv\Scripts\python.exe computer_vision\run_live_analytics.py --rtsp-url rtsp://127.0.0.1:8554/traffic --enable-db --no-display --continuous --max-reconnects 0 --drop-stale-frames
   ```

The dashboard uses the Vite development proxy to reach the API. The API is also available at <http://127.0.0.1:8000>; interactive API documentation is at <http://127.0.0.1:8000/docs>.

## Useful commands

Run the offline video test:

```powershell
.\.venv\Scripts\python.exe computer_vision\run_yolo_bytetrack_test.py --no-display
```

Run the test suites:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s computer_vision -p "test_*.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s backend -p "test_*.py" -v
```

## API endpoints

- `GET /api/health` - PostgreSQL connectivity
- `GET /api/summary` - IN/OUT totals and vehicle class/color breakdowns
- `GET /api/events` - recent events with optional filters
- `GET /api/video/status` - live analytics and frame status
- `GET /api/video/stream` - annotated MJPEG video stream
- `POST /api/counters/reset` - reset live IN/OUT counters

## Troubleshooting

- **Database connection fails:** Confirm PostgreSQL is running and the values in `.env` match your database, user, and password. Ensure `vehicle_events` exists by applying `database\schema.sql`.
- **Dashboard reports the video as inactive:** Start MediaMTX, publish a video or camera stream to `rtsp://127.0.0.1:8554/traffic`, then start the live analytics command.
- **`ffmpeg` is not recognized:** Install FFmpeg and add its `bin` directory to `PATH`.
- **YOLO model cannot be loaded:** Ensure `yolo11n.pt` is available in the project root and that the Python dependencies installed successfully.

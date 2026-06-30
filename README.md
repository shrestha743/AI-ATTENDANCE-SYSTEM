# AI Attendance System

Simple Flask-based face recognition attendance demo.

Setup

1. Create and activate a Python virtual environment.

```powershell
python -m venv venv
venv\Scripts\Activate.ps1  # PowerShell
pip install -r requirements.txt
```

2. Add known faces

Place one image per person in `images/known/` named like `Alice.jpg`, `Bob.png`.

3. Run the app

```powershell
python app.py
```

4. Open http://127.0.0.1:5000 and allow camera. Click "Capture & Recognize" to mark attendance.

Notes

- This demo uses the `face_recognition` library (dlib). Installing it may require build tools on Windows.
- For production use, use a proper database, secure endpoints, and a more robust face-model flow.
 
 Docker
 
 Build and run the app with Docker (recommended to avoid local dlib build issues):
 
 ```powershell
 docker build -t ai-attendance .
 docker run --rm -p 5000:5000 ai-attendance
 ```
 
 Windows notes — installing `face_recognition` / `dlib`
 
 - On Windows it's easiest to use the prebuilt wheels or use WSL2 (Ubuntu) to avoid building `dlib` locally.
 - If you prefer native Windows, install the Visual Studio Build Tools and CMake, then try:
 
 ```powershell
# from an elevated PowerShell
pip install cmake
pip install dlib
pip install face_recognition
```
 
 - If `dlib` fails to build, open a WSL2 Ubuntu shell and follow Linux installation steps (install `build-essential`, `cmake`) then `pip install face_recognition` there.
 
 Troubleshooting
 
 - If `pip install face_recognition` fails on Windows, use Docker or WSL2. The Docker image above includes system deps required to build `dlib`.

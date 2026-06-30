# AI Attendance System

AI-powered attendance system using Face Recognition and OpenCV for automated, real-time student attendance.

## Setup

1. Create and activate a Python virtual environment.

```powershell
python -m venv venv
venv\Scripts\Activate.ps1  # PowerShell
pip install -r requirements.txt
```

2. Add known faces

Place one image per person in `images/known/` named like `Alice.jpg` or `Bob.png`.

3. Run the app

```powershell
python app.py
```

4. Open `http://127.0.0.1:5000` and allow camera access.

## Notes

- This demo uses the `face_recognition` library (dlib) when available, with OpenCV fallback recognition.
- Installing `face_recognition` may require Visual Studio Build Tools and CMake on Windows.
- For production use, use a proper database, secure endpoints, and a more robust face-model flow.

## Docker

Build and run the app with Docker (recommended to avoid local dlib build issues):

```powershell
docker build -t ai-attendance .
docker run --rm -p 5000:5000 ai-attendance
```

## Windows notes — installing `face_recognition` / `dlib`

- On Windows it's easiest to use prebuilt wheels or use WSL2 (Ubuntu) to avoid building `dlib` locally.
- If you prefer native Windows, install the Visual Studio Build Tools and CMake, then try:

```powershell
pip install cmake
pip install dlib
pip install face_recognition
```

- If `dlib` fails to build, open a WSL2 Ubuntu shell and install `build-essential` and `cmake`, then run `pip install face_recognition` there.

## Troubleshooting

- If `pip install face_recognition` fails on Windows, use Docker or WSL2.
- The Docker image above includes system dependencies required to build `dlib`.


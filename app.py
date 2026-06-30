import os
import io
import base64
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import cv2
import numpy as np
try:
    import face_recognition
except Exception:
    face_recognition = None
import pandas as pd
import joblib
import pickle

BASE_DIR = os.path.dirname(__file__)
KNOWN_DIR = os.path.join(BASE_DIR, 'images', 'known') 
ATTENDANCE_CSV = os.path.join(BASE_DIR, 'attendance.csv')

app = Flask(__name__)

known_encodings = []
known_names = []
known_orb_data = []
classifier = None
MODEL_DIR = os.path.join(BASE_DIR, 'models')
CLASSIFIER_PATH = os.path.join(MODEL_DIR, 'classifier.pkl')
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)


def load_classifier():
    global classifier
    classifier = None
    if os.path.exists(CLASSIFIER_PATH):
        try:
            classifier = joblib.load(CLASSIFIER_PATH)
            print('Loaded classifier from', CLASSIFIER_PATH)
        except Exception as e:
            print('Failed loading classifier:', e)


def ensure_attendance_file():
    if not os.path.exists(ATTENDANCE_CSV):
        df = pd.DataFrame(columns=['name', 'timestamp'])
        df.to_csv(ATTENDANCE_CSV, index=False)


def load_known_faces():
    known_encodings.clear()
    known_names.clear()
    known_orb_data.clear()
    if not os.path.isdir(KNOWN_DIR):
        return
    if os.path.isdir(KNOWN_DIR):
        for fname in os.listdir(KNOWN_DIR):
            path = os.path.join(KNOWN_DIR, fname)
            if not os.path.isfile(path):
                continue
            name, ext = os.path.splitext(fname)
            if ext.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
            try:
                img = cv2.imread(path)
                if img is None:
                    continue
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
                descriptor = None
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    face_img = gray[y:y+h, x:x+w]
                    orb = cv2.ORB_create(500)
                    kps, desc = orb.detectAndCompute(face_img, None)
                    descriptor = desc
                known_orb_data.append({'name': name, 'descriptor': descriptor, 'path': path})
                if face_recognition is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    encs = face_recognition.face_encodings(img_rgb)
                    if len(encs) > 0:
                        known_encodings.append(encs[0])
                        known_names.append(name)
                        print(f'Loaded {name} from {fname}')
                else:
                    print(f'Prepared ORB descriptor for {name}')
            except Exception as e:
                print('Error loading', fname, e)
    models_dir = os.path.join(BASE_DIR, 'models')
    emb_path = os.path.join(models_dir, 'embeddings.npy')
    names_path = os.path.join(models_dir, 'names.pkl')
    if os.path.exists(emb_path) and os.path.exists(names_path):
        try:
            import pickle
            import numpy as _np
            ne = _np.load(emb_path)
            with open(names_path, 'rb') as f:
                nn = pickle.load(f)
            if len(ne) == len(nn) and len(ne) > 0:
                known_encodings.clear()
                known_names.clear()
                known_encodings.extend(list(ne))
                known_names.extend(list(nn))
                print('Loaded embeddings cache with', len(nn), 'entries')
        except Exception as e:
            print('Failed loading cached embeddings', e)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/recognize', methods=['POST'])
def recognize():
    data = request.get_json()
    img_b64 = data.get('image')
    if not img_b64:
        return jsonify({'error': 'no image'}), 400
    if ',' in img_b64:
        img_b64 = img_b64.split(',')[1]
    img_bytes = base64.b64decode(img_b64)
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return jsonify({'error': 'invalid image data'}), 400

    results = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if face_recognition is not None:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb)
        face_encodings = face_recognition.face_encodings(rgb, face_locations)
        for location, enc in zip(face_locations, face_encodings):
            top, right, bottom, left = location
            name = 'Unknown'
            if len(known_encodings) > 0:
                distances = face_recognition.face_distance(known_encodings, enc)
                best_idx = np.argmin(distances)
                if distances[best_idx] < 0.6:
                    name = known_names[best_idx]
                    mark_attendance(name)
            results.append({
                'name': name,
                'box': [left, top, right, bottom]
            })
    else:
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
        orb = cv2.ORB_create(500)
        for (x, y, w, h) in faces:
            face_img = gray[y:y+h, x:x+w]
            kps, desc = orb.detectAndCompute(face_img, None)
            name = 'Unknown'
            best_score = 0
            for known in known_orb_data:
                if known['descriptor'] is None or desc is None:
                    continue
                bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
                matches = bf.match(desc, known['descriptor'])
                if not matches:
                    continue
                score = sum([m.distance for m in matches]) / len(matches)
                if best_score == 0 or score < best_score:
                    best_score = score
                    if score < 50:
                        name = known['name']
                        mark_attendance(name)
            results.append({
                'name': name,
                'box': [x, y, x + w, y + h]
            })

    if face_recognition is None:
        message = 'face_recognition unavailable: using OpenCV fallback'
    else:
        message = 'face_recognition active'

    return jsonify({'results': results, 'message': message})


@app.route('/add_face')
def add_face():
    return render_template('add_face.html')


@app.route('/save_face', methods=['POST'])
def save_face():
    data = request.get_json()
    img_b64 = data.get('image')
    name = data.get('name')
    if not img_b64 or not name:
        return jsonify({'error': 'missing image or name'}), 400
    if ',' in img_b64:
        img_b64 = img_b64.split(',')[1]
    try:
        img_bytes = base64.b64decode(img_b64)
    except Exception:
        return jsonify({'error': 'invalid image data'}), 400
    # ensure known dir
    os.makedirs(KNOWN_DIR, exist_ok=True)
    # sanitize filename
    safe = secure_filename(name)
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    fname = f"{safe}_{timestamp}.jpg"
    path = os.path.join(KNOWN_DIR, fname)
    # write file
    try:
        with open(path, 'wb') as f:
            f.write(img_bytes)
    except Exception as e:
        return jsonify({'error': str(e)}), 500
    # reload known faces
    load_known_faces()
    # invalidate classifier when new faces added
    global classifier
    classifier = None
    return jsonify({'saved': fname})


def mark_attendance(name: str):
    ensure_attendance_file()
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
    except Exception:
        df = pd.DataFrame(columns=['name', 'timestamp'])
    # avoid duplicate entries for same name today
    today = datetime.now().date()
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    if not ((df['name'] == name) & (df['timestamp'].dt.date == today)).any():
        new = {'name': name, 'timestamp': datetime.now().isoformat()}
        df = df.append(new, ignore_index=True)
        df.to_csv(ATTENDANCE_CSV, index=False)


@app.route('/attendance')
def attendance():
    ensure_attendance_file()
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
    except Exception:
        df = pd.DataFrame(columns=['name', 'timestamp'])
    records = df.to_dict(orient='records')
    return render_template('attendance.html', records=records)


@app.route('/dashboard_data')
def dashboard_data():
    ensure_attendance_file()
    try:
        df = pd.read_csv(ATTENDANCE_CSV)
    except Exception:
        df = pd.DataFrame(columns=['name', 'timestamp'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.sort_values(by='timestamp', ascending=False)
    records = df.to_dict(orient='records')
    known = []
    if os.path.isdir(KNOWN_DIR):
        for fname in sorted(os.listdir(KNOWN_DIR)):
            path = os.path.join(KNOWN_DIR, fname)
            if not os.path.isfile(path):
                continue
            root, ext = os.path.splitext(fname)
            if ext.lower() in ['.jpg', '.jpeg', '.png']:
                known.append({'name': root, 'image': f'/images/known/{fname}'})
    return jsonify({'attendance': records[:10], 'known_faces': known})


@app.route('/reload_known')
def reload_known():
    load_known_faces()
    loaded = len(known_names) if len(known_names) > 0 else len(known_orb_data)
    return jsonify({'loaded': loaded})


@app.route('/images/<path:filename>')
def images(filename):
    return send_from_directory(os.path.join(BASE_DIR, 'images'), filename)


if __name__ == '__main__':
    ensure_attendance_file()
    load_known_faces()
    app.run(host='0.0.0.0', port=5000, debug=True)

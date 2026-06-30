import os
import pickle
import numpy as np
import face_recognition

BASE = os.path.dirname(os.path.dirname(__file__))
KNOWN_DIR = os.path.join(BASE, 'images', 'known')
OUT_EMB = os.path.join(BASE, 'models', 'embeddings.npy')
OUT_NAMES = os.path.join(BASE, 'models', 'names.pkl')

os.makedirs(os.path.dirname(OUT_EMB), exist_ok=True)

encs = []
names = []

if not os.path.isdir(KNOWN_DIR):
    print('No known images found at', KNOWN_DIR)
    exit(1)

for fname in os.listdir(KNOWN_DIR):
    path = os.path.join(KNOWN_DIR, fname)
    if not os.path.isfile(path):
        continue
    name, _ = os.path.splitext(fname)
    try:
        img = face_recognition.load_image_file(path)
        e = face_recognition.face_encodings(img)
        if len(e) > 0:
            encs.append(e[0])
            names.append(name)
            print('Encoded', name)
        else:
            print('No face found in', fname)
    except Exception as ex:
        print('Error', fname, ex)

if len(encs) == 0:
    print('No embeddings generated')
else:
    np.save(OUT_EMB, np.array(encs))
    with open(OUT_NAMES, 'wb') as f:
        pickle.dump(names, f)
    print('Saved embeddings to', OUT_EMB)
    print('Saved names to', OUT_NAMES)

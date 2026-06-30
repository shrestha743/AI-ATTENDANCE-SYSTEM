import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

BASE = os.path.dirname(os.path.dirname(__file__))
EMB_PATH = os.path.join(BASE, 'models', 'embeddings.npy')
NAMES_PATH = os.path.join(BASE, 'models', 'names.pkl')
OUT_PATH = os.path.join(BASE, 'models', 'classifier.pkl')

if not os.path.exists(EMB_PATH) or not os.path.exists(NAMES_PATH):
    print('Embeddings or names missing. Run scripts/build_embeddings.py first.')
    exit(1)

X = np.load(EMB_PATH)
with open(NAMES_PATH,'rb') as f:
    names = pickle.load(f)

le = LabelEncoder()
y = le.fit_transform(names)

# simple logistic regression classifier
clf = LogisticRegression(max_iter=1000)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
print('Accuracy:', accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=le.classes_))

# save model and label encoder
import joblib
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
joblib.dump((clf, le), OUT_PATH)
print('Saved classifier to', OUT_PATH)

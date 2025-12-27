import os
import cv2
import time
import pickle
import numpy as np
from deepface import DeepFace
from datetime import datetime

KNOWN_DIR = "known_faces"
LOG_FILE = "access_log.txt"

MODEL_NAME = "Facenet512"
DETECTOR_BACKEND = "opencv"
ENFORCE_DETECTION = True

# umbral de distancia (coseno). ajusta según tus pruebas:
# más bajo = más estricto. típico puede estar entre 0.25 y 0.40 según modelo/detector.
COSINE_THRESHOLD = 0.30

# permisos de ejemplo
PERMISSIONS = {
    "jorge": {"door": True, "admin": True},
    "invitado": {"door": True, "admin": False},
}

def log_event(message: str):
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{stamp}] {message}\n")

def load_known():
    people = []
    if not os.path.exists(KNOWN_DIR):
        return people

    for fn in os.listdir(KNOWN_DIR):
        if fn.lower().endswith(".pkl"):
            path = os.path.join(KNOWN_DIR, fn)
            with open(path, "rb") as f:
                obj = pickle.load(f)
            people.append(obj)
    return people

def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
    return float(1.0 - np.dot(a, b) / denom)

def get_embedding(bgr_frame: np.ndarray) -> np.ndarray:
    reps = DeepFace.represent(
        img_path=bgr_frame,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=ENFORCE_DETECTION,
        align=True
    )
    if not reps:
        raise ValueError("no se obtuvo representación facial.")
    return np.array(reps[0]["embedding"], dtype=np.float32)

def best_match(embedding: np.ndarray, known_people):
    if not known_people:
        return None, None
    best_name = None
    best_dist = 1e9
    for p in known_people:
        # importante: usa embeddings del mismo MODEL_NAME
        emb_k = p["embedding"]
        d = cosine_distance(embedding, emb_k)
        if d < best_dist:
            best_dist = d
            best_name = p["name"]
    return best_name, best_dist

def has_permission(user: str, perm: str) -> bool:
    return bool(PERMISSIONS.get(user.lower(), {}).get(perm, False))

def main():
    known_people = load_known()
    if not known_people:
        print("no hay rostros registrados. corre enroll_deepface.py primero.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("no se pudo abrir la cámara.")
        return

    print("presiona 'q' para salir.")
    cooldown = 3
    last_action = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("no se pudo leer frame.")
            break

        label = "sin cara / desconocido"
        try:
            emb = get_embedding(frame)
            name, dist = best_match(emb, known_people)

            if name is not None and dist is not None and dist <= COSINE_THRESHOLD:
                label = f"{name} (cos={dist:.2f})"

                now = time.time()
                if now - last_action > cooldown:
                    if has_permission(name, "door"):
                        msg = f"asistencia guardada para {name}"
                        print(msg)
                        log_event(msg)
                    else:
                        msg = f"acceso denegado a {name} (sin permiso door)"
                        print(msg)
                        log_event(msg)
                    last_action = now
            else:
                if dist is not None:
                    label = f"desconocido (cos={dist:.2f})"

        except Exception:
            # no detectó cara o falló detector
            pass

        cv2.putText(frame, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.imshow("acceso (deepface)", frame)

        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

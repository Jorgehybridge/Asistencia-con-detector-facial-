import os
import cv2
import time
import pickle
import numpy as np
from deepface import DeepFace

KNOWN_DIR = "known_faces"

# puedes cambiar esto:
MODEL_NAME = "Facenet512"      # bueno y bastante usado
DETECTOR_BACKEND = "opencv"   # simple y rápido (también: mtcnn, retinaface, mediapipe, ssd)
ENFORCE_DETECTION = True      # si no detecta cara, lanza error

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def get_embedding(bgr_frame: np.ndarray) -> np.ndarray:
    # represent devuelve una lista de resultados (uno por cara encontrada)
    reps = DeepFace.represent(
        img_path=bgr_frame,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=ENFORCE_DETECTION,
        align=True
    )
    if not reps:
        raise ValueError("no se obtuvo representación facial.")
    # si hay varias caras, tomamos la primera
    emb = np.array(reps[0]["embedding"], dtype=np.float32)
    return emb

def main():
    ensure_dir(KNOWN_DIR)

    name = input("nombre/usuario a registrar: ").strip()
    if not name:
        print("nombre inválido.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("no se pudo abrir la cámara.")
        return

    print("mira a la cámara. presiona 's' para guardar, 'q' para salir.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("no se pudo leer frame.")
            break

        cv2.imshow("registro (deepface)", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord("s"):
            try:
                emb = get_embedding(frame)
                out_path = os.path.join(KNOWN_DIR, f"{name}.pkl")
                with open(out_path, "wb") as f:
                    pickle.dump(
                        {
                            "name": name,
                            "model": MODEL_NAME,
                            "detector": DETECTOR_BACKEND,
                            "embedding": emb,
                            "created_at": time.time(),
                        },
                        f
                    )
                print(f"registro guardado en: {out_path}")
                break
            except Exception as e:
                print(f"no se pudo registrar (¿no detecta cara?): {e}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

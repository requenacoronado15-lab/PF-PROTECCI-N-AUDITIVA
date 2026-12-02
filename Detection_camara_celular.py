"""
DETECCION SIMPLE CON YOLO11 (sin reglas, sin filtros): muestra TODO lo que ve el modelo.
Sirve para saber si el modelo (best.pt) reconoce algo y con que confianza.

Pon este archivo y best.pt en la MISMA carpeta.
    python Deteccion_Simple.py                      # DroidCam
    python Deteccion_Simple.py --fuente 0           # webcam de la PC
    python Deteccion_Simple.py --fuente video.mp4   # video
    python Deteccion_Simple.py --conf 0.05          # mas sensible

Teclas:  [ / ] = bajar / subir la confianza minima | F = pantalla completa | S = guardar captura | ESC = salir
"""
import argparse, os, threading, time
import cv2
from ultralytics import YOLO

URL_DROIDCAM = "http://192.168.1.38:4747/video"      # IP que muestra la app DroidCam
RAIZ = os.path.dirname(os.path.abspath(__file__))
VENTANA = "Deteccion YOLO11"

ap = argparse.ArgumentParser()
ap.add_argument("--fuente", default=URL_DROIDCAM)
ap.add_argument("--modelo", default=os.path.join(RAIZ, "best.pt"))
ap.add_argument("--conf", type=float, default=0.10)
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()

modelo = YOLO(a.modelo)
print("Clases del modelo:", modelo.names)

fuente = int(a.fuente) if a.fuente.isdigit() else a.fuente
cap = cv2.VideoCapture(fuente)
if not cap.isOpened():
    raise SystemExit("No se pudo abrir la fuente de video: " + str(a.fuente))

# Hilo que guarda solo el cuadro mas reciente (evita retraso con DroidCam)
ultimo = {"frame": None, "ok": True}
def leer():
    while ultimo["ok"]:
        r, f = cap.read()
        if not r:
            ultimo["ok"] = False
            break
        ultimo["frame"] = f
        if isinstance(fuente, str) and os.path.isfile(fuente):
            time.sleep(1 / (cap.get(cv2.CAP_PROP_FPS) or 25))
threading.Thread(target=leer, daemon=True).start()

conf, completa, n_cap, previo = a.conf, False, 0, ""
os.makedirs(os.path.join(RAIZ, "evidencias"), exist_ok=True)
cv2.namedWindow(VENTANA, cv2.WINDOW_NORMAL)

while ultimo["ok"]:
    frame = ultimo["frame"]
    if frame is None:
        time.sleep(0.01)
        continue
    frame = frame.copy()
    r = modelo.predict(frame, conf=conf, imgsz=a.imgsz, verbose=False)[0]
    vista = r.plot()                                    # dibuja cajas, nombre de clase y confianza

    resumen = ", ".join(f"{modelo.names[int(b.cls)]} {float(b.conf):.2f}" for b in r.boxes)
    if resumen != previo:                               # imprime en la terminal solo cuando cambia
        print(f"[conf>={conf:.2f}] " + (resumen if resumen else "(nada detectado)"))
        previo = resumen
    cv2.rectangle(vista, (0, 0), (vista.shape[1], 36), (30, 30, 30), -1)
    cv2.putText(vista, f"Detecciones: {len(r.boxes)} | Conf minima: {conf:.2f}  ([ ] cambia)",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow(VENTANA, vista)

    k = cv2.waitKey(1) & 0xFF
    if k == 27:
        break
    elif k == ord("]"):
        conf = min(0.95, conf + 0.05)
    elif k == ord("["):
        conf = max(0.01, conf - 0.05)
    elif k in (ord("f"), ord("F")):
        completa = not completa
        cv2.setWindowProperty(VENTANA, cv2.WND_PROP_FULLSCREEN,
                              cv2.WINDOW_FULLSCREEN if completa else cv2.WINDOW_NORMAL)
    elif k in (ord("s"), ord("S")):
        n_cap += 1
        cv2.imwrite(os.path.join(RAIZ, "evidencias", f"captura_{n_cap}.jpg"), frame)

ultimo["ok"] = False
cap.release()
cv2.destroyAllWindows()


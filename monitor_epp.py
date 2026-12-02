"""
MONITOR DE EPP CON YOLO11 (casco, chaleco, proteccion auditiva) + alertas y registro de eventos.

    python monitor_epp.py                       # DroidCam (edita URL_DROIDCAM)
    python monitor_epp.py --fuente 0 --ruido 90 # webcam y ruido simulado de 90 dB
    python monitor_epp.py --fuente video.mp4

Teclas: [ / ] = bajar/subir ruido simulado 5 dB | S = captura | ESC = salir
Genera: evidencias/eventos.jsonl y evidencias/evento_AAAAMMDD_HHMMSS_NIVEL.jpg
"""
import argparse, json, os, threading, time
from collections import Counter, deque
from datetime import datetime
import cv2
from ultralytics import YOLO
from reglas_epp import evaluar

URL_DROIDCAM = "http://192.168.1.38:4747/video"
RAIZ = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--fuente", default=URL_DROIDCAM)
ap.add_argument("--modelo", default=os.path.join(RAIZ, "best.pt"))
ap.add_argument("--conf", type=float, default=0.50)
ap.add_argument("--ruido", type=float, default=90.0, help="nivel de ruido (dB) del sonometro o simulado")
ap.add_argument("--umbral-ruido", type=float, default=85.0)
ap.add_argument("--ventana", type=int, default=10, help="cuadros de la ventana temporal")
ap.add_argument("--minimo", type=int, default=3, help="apariciones minimas en la ventana")
ap.add_argument("--pausa", type=float, default=5.0, help="segundos minimos entre eventos iguales")
a = ap.parse_args()

modelo = YOLO(a.modelo)
cap = cv2.VideoCapture(int(a.fuente) if a.fuente.isdigit() else a.fuente)
if not cap.isOpened():
    raise SystemExit("No se pudo abrir la fuente: " + a.fuente)
carpeta = os.path.join(RAIZ, "evidencias"); os.makedirs(carpeta, exist_ok=True)

ultimo = {"f": None, "ok": True}
def leer():
    while ultimo["ok"]:
        r, f = cap.read()
        if not r: ultimo["ok"] = False; break
        ultimo["f"] = f
threading.Thread(target=leer, daemon=True).start()

hist, ruido, prev, t_prev = deque(maxlen=a.ventana), a.ruido, None, 0
COL = {"OK": (60, 180, 75), "ADVERTENCIA": (0, 165, 255), "CRITICA": (0, 0, 230)}
while ultimo["ok"]:
    f = ultimo["f"]
    if f is None: time.sleep(0.01); continue
    f = f.copy()
    r = modelo.predict(f, conf=a.conf, imgsz=640, verbose=False)[0]
    hist.append(Counter(modelo.names[int(b.cls)] for b in r.boxes))
    # conteo estable: maximo por clase que se sostiene en >= `minimo` cuadros de la ventana
    estable = {}
    for c in modelo.names.values():
        v = sorted((h.get(c, 0) for h in hist), reverse=True)
        estable[c] = v[a.minimo - 1] if len(v) >= a.minimo else 0
    ev = evaluar(estable, ruido, a.umbral_ruido)
    vista = r.plot()
    cv2.rectangle(vista, (0, 0), (vista.shape[1], 30 + 24 * len(ev["mensajes"])), (30, 30, 30), -1)
    cv2.putText(vista, f"{ev['nivel']} | ruido {ruido:.0f} dB | trabajadores {ev['trabajadores']}", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, COL[ev["nivel"]], 2, cv2.LINE_AA)
    for i, m in enumerate(ev["mensajes"]):
        cv2.putText(vista, m, (10, 46 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if ev["nivel"] != "OK" and (ev["mensajes"] != prev or time.time() - t_prev > 30) and time.time() - t_prev > a.pausa:
        ahora = datetime.now(); nombre = f"evento_{ahora:%Y%m%d_%H%M%S}_{ev['nivel']}.jpg"
        cv2.imwrite(os.path.join(carpeta, nombre), vista)
        reg = {"fecha": ahora.strftime("%Y-%m-%dT%H:%M:%S"), **ev, "captura": nombre}
        with open(os.path.join(carpeta, "eventos.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
        print(reg["fecha"], ev["nivel"], *ev["mensajes"], sep=" | ")
        prev, t_prev = ev["mensajes"], time.time()
    cv2.imshow("Monitor EPP YOLO11", vista)
    k = cv2.waitKey(1) & 0xFF
    if k == 27: break
    elif k == ord("]"): ruido += 5
    elif k == ord("["): ruido = max(0, ruido - 5)
    elif k in (ord("s"), ord("S")): cv2.imwrite(os.path.join(carpeta, f"captura_{int(time.time())}.jpg"), vista)
ultimo["ok"] = False; cap.release(); cv2.destroyAllWindows()

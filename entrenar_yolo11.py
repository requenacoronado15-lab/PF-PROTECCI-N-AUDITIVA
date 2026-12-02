"""Entrenamiento (Google Colab). Dataset exportado de Roboflow en formato YOLOv11 (data.yaml).
Parametros iguales a los guardados en best.pt: yolo11s.pt, 100 epocas, imgsz 640, batch 16, AdamW, patience 20."""
from ultralytics import YOLO

modelo = YOLO("yolo11s.pt")
modelo.train(data="/content/PF-Proteccion-Auditiva-1/data.yaml", epochs=100, imgsz=640,
             batch=16, patience=20, optimizer="AdamW", name="epp_audicion")
print(modelo.val())          # metricas en validacion; los pesos quedan en runs/detect/.../weights/best.pt

# Verificación de EPP (casco, chaleco, protección auditiva) con YOLO11
UTP – Herramientas de desarrollo profesional Civil. Cordova Rojas Maicol · Moreno Viera Erick Ericson · Requena Coronado Ricardo Francisco.

Clases: Casco, Casco con proteccion auditiva, Chaleco, Proteccion auditiva.

```
pip install -r requirements.txt
# copia ../4_modelo/best.pt junto a los scripts
python deteccion_simple.py --fuente 0        # ver todo lo que detecta el modelo
python monitor_epp.py --fuente 0 --ruido 90  # reglas + alertas + eventos.jsonl
```
- `reglas_epp.py`: reglas de decisión (ruido, casco, chaleco, protección auditiva).
- `entrenar_yolo11.py`: entrenamiento en Colab (yolo11s, 100 épocas, 640, batch 16, AdamW).
- Resultados: abrir `../5_aplicacion_html/index.html`.

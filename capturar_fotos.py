import os
import sys
import time
from datetime import datetime

import cv2

# Uso: python capturar_fotos.py <menta|no_menta> <cantidad> [segundos_entre_fotos]
clase = sys.argv[1]
total = int(sys.argv[2])
pausa = int(sys.argv[3]) if len(sys.argv) > 3 else 20

carpeta = os.path.expanduser(f"~/fotos_sesion/{clase}")
os.makedirs(carpeta, exist_ok=True)

# Mismo criterio que sistema_invernadero.py: probar varios índices de cámara
cap = None
for i in range(4):
    c = cv2.VideoCapture(i)
    if c.isOpened():
        ok, _ = c.read()
        if ok:
            cap = c
            print(f"[CAMARA] Usando /dev/video{i}")
            break
    c.release()

if cap is None:
    sys.exit("No se pudo abrir la cámara. ¿Está detenido el servicio invernadero?")

time.sleep(2)
for _ in range(10):
    cap.read()

for _ in range(total):
    ok, frame = cap.read()
    if ok:
        h, w = frame.shape[:2]
        m = min(h, w)
        x, y = (w - m) // 2, (h - m) // 2
        cuadrado = frame[y:y + m, x:x + m]
        nombre = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
        cv2.imwrite(os.path.join(carpeta, nombre), cuadrado)
        print(f"[{clase}] {nombre}", flush=True)
    time.sleep(pausa)

cap.release()
print("Listo.")

import os
import sys

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

# Uso: python probar_modelo.py <carpeta_con_jpg>
# Clasifica cada foto con model.tflite (la misma versión que usa el sistema)
carpeta = sys.argv[1]
etiquetas = [linea.strip().split(" ", 1)[-1] for linea in open("labels.txt")]

interprete = Interpreter(model_path="model.tflite")
interprete.allocate_tensors()
entrada = interprete.get_input_details()[0]
salida = interprete.get_output_details()[0]
_, alto, ancho, _ = entrada["shape"]

for nombre in sorted(os.listdir(carpeta)):
    if not nombre.lower().endswith(".jpg"):
        continue
    img = cv2.imread(os.path.join(carpeta, nombre))
    if img is None:
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (ancho, alto))
    interprete.set_tensor(entrada["index"], np.expand_dims(img, axis=0).astype(np.uint8))
    interprete.invoke()
    probs = interprete.get_tensor(salida["index"])[0].astype(np.float32) / 255.0
    idx = int(np.argmax(probs))
    print(f"{nombre:45s} {etiquetas[idx]:10s} {probs[idx] * 100:5.1f} %   menta={probs[0] * 100:5.1f} %")

import csv
import json
import os
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import paho.mqtt.client as mqtt
from ai_edge_litert.interpreter import Interpreter
from flask import Flask, Response
from gpiozero import OutputDevice

# === MODELO Y CÁMARA ===
MODEL_PATH = "model.tflite"
LABELS_PATH = "labels.txt"
INTERVALO_CLASIFICACION = 10      # segundos entre clasificaciones
PUERTO_WEB = 8080
UMBRAL_CONFIANZA = 85             # % por debajo del cual la clasificación se marca como dudosa
LECTURAS_ESTABLES = 3             # lecturas iguales seguidas para cambiar la etiqueta mostrada
LECTURAS_CONFIRMACION = 3         # lecturas confiables seguidas de "menta" para permitir actuadores automáticos
CARPETA_DUDOSOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "casos_dudosos")
INTERVALO_GUARDADO_DUDOSO = 60    # segundos mínimos entre fotos dudosas guardadas

# === MQTT ===
BROKER = "localhost"
PUERTO_BROKER = 1883
TOPIC_SENSORES = "invernadero/sensores"
TOPIC_PLANTA = "invernadero/planta"
TOPIC_ACTUADORES = "invernadero/actuadores"
TOPIC_COMANDOS = "invernadero/comandos"   # Botones experimentales de Node-RED

# === RIEGO ===
BOMBA_GPIO = 17                   # Canal 1 del módulo de relés (pin físico 11)
UMBRAL_SUELO = 40                 # Índice relativo 0-100. PROVISIONAL: ajustar tras calibrar
RIEGO_SEG = 3
ESPERA_SEG = 1200                  # 20 minutos entre riegos
MAX_RIEGOS_HORA = 3

# === CONTROL MANUAL (EXPERIMENTAL) ===
VENTILADOR_GPIO = 27              # Canal 2 del módulo de relés (pin físico 13)
VENTILACION_MANUAL_SEG = 30       # El ventilador se apaga solo después de este tiempo
ESPERA_MANUAL_SEG = 60            # Tiempo mínimo entre dos riegos manuales

# === VENTILADOR AUTOMÁTICO POR TEMPERATURA ===
TEMP_VENT_ON = 33                 # °C: enciende el ventilador (PROVISIONAL)
TEMP_VENT_OFF = 30               # °C: se apaga solo si la temperatura bajó de este valor
HUM_VENT_ON = 65                  # % humedad ambiental: enciende el ventilador (evita hongos)
HUM_VENT_OFF = 60                 # % humedad ambiental: se apaga solo si bajó de este valor
VENTILACION_AUTO_MAX_SEG = 600    # Tope por encendido automático; si sigue caliente, vuelve a encender

# === REGISTRO ===
CARPETA = os.path.dirname(os.path.abspath(__file__))
REGISTRO_CSV = os.path.join(CARPETA, "registro_invernadero.csv")
REGISTRO_RIEGOS_CSV = os.path.join(CARPETA, "registro_riegos.csv")
REGISTRO_MANUAL_CSV = os.path.join(CARPETA, "registro_manual.csv")
INTERVALO_REGISTRO = 60           # segundos entre filas del registro

estado = {
    "frame": None,
    "planta": "Esperando",
    "confianza": 0.0,
    "confiable": False,
    "sensores": {},
    "bomba": "off",
    "ventilador": "off",
    "menta_confirmada": False,      # True solo si hay "menta" confiable en las últimas lecturas
}
lock = threading.Lock()
riego_lock = threading.Lock()        # Evita dos riegos simultáneos (automático y manual)
ventilador_lock = threading.Lock()
ventilador_parar = threading.Event()
bomba = OutputDevice(BOMBA_GPIO, active_high=True, initial_value=False)
ventilador = OutputDevice(VENTILADOR_GPIO, active_high=True, initial_value=False)
cliente = None
ultimo_riego = 0.0
ultimo_riego_manual = 0.0
historial_riegos = []
ultimo_registro = 0.0
ultimas_lecturas = deque(maxlen=LECTURAS_ESTABLES)
ultimas_confirmaciones = deque(maxlen=LECTURAS_CONFIRMACION)
ultimo_guardado_dudoso = 0.0

app = Flask(__name__)


# ---------- CÁMARA ----------

def abrir_camara():
    # Al reconectar la C920 el número de /dev/videoN puede cambiar; se prueban varios
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"[CAMARA] Usando /dev/video{i}")
                return cap
        cap.release()
    return None


def leer_camara():
    cap = abrir_camara()
    if cap is None:
        print("[ERROR] No se pudo abrir la cámara.")
        return
    time.sleep(2)
    for _ in range(10):
        cap.read()
    while True:
        ret, frame = cap.read()
        if ret:
            with lock:
                estado["frame"] = frame
        else:
            time.sleep(0.5)


# ---------- CLASIFICACIÓN ----------

def cargar_etiquetas():
    with open(LABELS_PATH, "r") as f:
        return [line.strip().split(" ", 1)[-1].lower() for line in f.readlines()]


def recortar_cuadrado(frame):
    h, w, _ = frame.shape
    min_dim = min(h, w)
    inicio_x = (w - min_dim) // 2
    inicio_y = (h - min_dim) // 2
    return frame[inicio_y:inicio_y + min_dim, inicio_x:inicio_x + min_dim]


def guardar_dudoso(frame, etiqueta, conf):
    global ultimo_guardado_dudoso
    ahora = time.time()
    if ahora - ultimo_guardado_dudoso < INTERVALO_GUARDADO_DUDOSO:
        return
    ultimo_guardado_dudoso = ahora
    os.makedirs(CARPETA_DUDOSOS, exist_ok=True)
    nombre = f"{datetime.now():%Y%m%d_%H%M%S}_{etiqueta}_{conf * 100:.0f}.jpg"
    cv2.imwrite(os.path.join(CARPETA_DUDOSOS, nombre), recortar_cuadrado(frame))


def clasificar(interpreter, detalles_in, detalles_out, etiquetas, frame):
    _, alto, ancho, _ = detalles_in[0]["shape"]
    tipo = detalles_in[0]["dtype"]

    cuadrado = recortar_cuadrado(frame)
    cv2.imwrite("captura_actual.jpg", cuadrado)

    img = cv2.cvtColor(cuadrado, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (ancho, alto))

    if tipo == np.uint8:
        entrada = np.expand_dims(img, axis=0).astype(np.uint8)
    else:
        entrada = (np.expand_dims(img, axis=0).astype(np.float32) / 127.5) - 1.0

    interpreter.set_tensor(detalles_in[0]["index"], entrada)
    interpreter.invoke()

    salida = interpreter.get_tensor(detalles_out[0]["index"])[0]
    idx = int(np.argmax(salida))
    conf = float(salida[idx]) / (255.0 if tipo == np.uint8 else 1.0)
    return etiquetas[idx].upper(), conf


def hilo_clasificacion(interpreter, detalles_in, detalles_out, etiquetas):
    while True:
        with lock:
            frame = None if estado["frame"] is None else estado["frame"].copy()
        if frame is not None:
            etiqueta, conf = clasificar(interpreter, detalles_in, detalles_out, etiquetas, frame)
            confiable = conf * 100 >= UMBRAL_CONFIANZA
            ultimas_lecturas.append(etiqueta)
            # Actuadores automáticos solo actúan con menta confiable y sostenida
            ultimas_confirmaciones.append(etiqueta == "MENTA" and confiable)
            with lock:
                estado["menta_confirmada"] = (
                    len(ultimas_confirmaciones) == LECTURAS_CONFIRMACION and all(ultimas_confirmaciones)
                )
            # La etiqueta mostrada solo cambia si las últimas lecturas coinciden
            if len(ultimas_lecturas) == LECTURAS_ESTABLES and len(set(ultimas_lecturas)) == 1:
                with lock:
                    estado["planta"] = etiqueta
            with lock:
                estado["confianza"] = round(conf * 100, 1)
                estado["confiable"] = confiable
                planta_mostrada = estado["planta"]
            cliente.publish(TOPIC_PLANTA, json.dumps({
                "planta": planta_mostrada,
                "confianza": round(conf * 100, 1),
                "confiable": confiable,
            }))
            print(f"[PLANTA] {etiqueta} {conf * 100:.1f} % (mostrada: {planta_mostrada}, confiable: {confiable})")
            if not confiable:
                guardar_dudoso(frame, etiqueta, conf)
        time.sleep(INTERVALO_CLASIFICACION)


# ---------- REGISTRO ----------

def escribir_csv(ruta, encabezado, fila):
    nuevo = not os.path.exists(ruta)
    with open(ruta, "a", newline="") as f:
        escritor = csv.writer(f)
        if nuevo:
            escritor.writerow(encabezado)
        escritor.writerow(fila)


def registrar_medicion(datos):
    global ultimo_registro
    ahora = time.time()
    if ahora - ultimo_registro < INTERVALO_REGISTRO:
        return
    ultimo_registro = ahora
    with lock:
        planta, conf, bomba_estado = estado["planta"], estado["confianza"], estado["bomba"]
    escribir_csv(
        REGISTRO_CSV,
        ["fecha_hora", "planta", "confianza", "temperatura", "humedad_ambiental",
         "humedad_suelo", "indice_uv", "bomba"],
        [datetime.now().isoformat(timespec="seconds"), planta, conf,
         datos.get("temperatura"), datos.get("humedad-ambiental"),
         datos.get("humedad-suelo"), datos.get("indice-uv"), bomba_estado],
    )


# ---------- RIEGO ----------

def publicar_actuadores():
    with lock:
        datos = {"bomba": estado["bomba"], "ventilador": estado["ventilador"]}
    cliente.publish(TOPIC_ACTUADORES, json.dumps(datos))


def puede_regar(ahora):
    global historial_riegos
    historial_riegos = [t for t in historial_riegos if ahora - t < 3600]
    if len(historial_riegos) >= MAX_RIEGOS_HORA:
        return False, "límite de riegos por hora alcanzado"
    if ahora - ultimo_riego < ESPERA_SEG:
        return False, "esperando tiempo de absorción"
    return True, ""


def registrar_manual(accion, duracion):
    escribir_csv(
        REGISTRO_MANUAL_CSV,
        ["fecha_hora", "accion", "duracion_s"],
        [datetime.now().isoformat(timespec="seconds"), accion, duracion],
    )


def regar(humedad, origen="auto"):
    global ultimo_riego
    if not riego_lock.acquire(blocking=False):
        print("[RIEGO] Ya hay un riego en curso, se omite")
        return
    try:
        if origen == "auto":
            print(f"[RIEGO] Humedad {humedad} % bajo {UMBRAL_SUELO} %. Bomba encendida {RIEGO_SEG} s")
        else:
            print(f"[MANUAL] Riego manual. Bomba encendida {RIEGO_SEG} s")
        with lock:
            estado["bomba"] = "on"
        publicar_actuadores()

        bomba.on()
        time.sleep(RIEGO_SEG)
        bomba.off()

        # El riego manual también cuenta, para que el automático no riegue justo después
        ultimo_riego = time.time()
        historial_riegos.append(ultimo_riego)
        with lock:
            estado["bomba"] = "off"
        publicar_actuadores()

        if origen == "auto":
            escribir_csv(
                REGISTRO_RIEGOS_CSV,
                ["fecha_hora", "humedad_suelo_antes", "duracion_s"],
                [datetime.now().isoformat(timespec="seconds"), humedad, RIEGO_SEG],
            )
        else:
            registrar_manual("riego", RIEGO_SEG)
        print("[RIEGO] Bomba apagada")
    finally:
        riego_lock.release()


# ---------- CONTROL MANUAL (EXPERIMENTAL) ----------

def ventilar(segundos):
    if not ventilador_lock.acquire(blocking=False):
        print("[MANUAL] El ventilador ya está encendido")
        return
    try:
        ventilador_parar.clear()
        print(f"[MANUAL] Ventilador encendido (máximo {segundos} s)")
        with lock:
            estado["ventilador"] = "on"
        publicar_actuadores()
        inicio = time.time()

        ventilador.on()
        ventilador_parar.wait(segundos)   # Termina antes si se pulsa "Apagar ventilador"
        ventilador.off()

        with lock:
            estado["ventilador"] = "off"
        publicar_actuadores()
        registrar_manual("ventilacion", round(time.time() - inicio, 1))
        print("[MANUAL] Ventilador apagado")
    finally:
        ventilador_lock.release()


def controlar_ventilador(datos):
    temperatura = datos.get("temperatura")
    humedad = datos.get("humedad-ambiental")
    if temperatura is None or humedad is None:
        return
    with lock:
        encendido = estado["ventilador"] == "on"
        sin_confirmar = not estado["menta_confirmada"]
    # Se enciende si cualquiera de las dos condiciones se cumple,
    # y solo se apaga cuando ambas están por debajo de sus valores de apagado.
    necesita = temperatura >= TEMP_VENT_ON or humedad >= HUM_VENT_ON
    puede_apagar = temperatura <= TEMP_VENT_OFF and humedad <= HUM_VENT_OFF
    if necesita and not encendido:
        if sin_confirmar:
            print(f"[VENTILADOR] Temperatura {temperatura} °C, humedad {humedad} %: bloqueado, menta no confirmada")
        else:
            print(f"[VENTILADOR] Temperatura {temperatura} °C, humedad {humedad} %: encendiendo")
            threading.Thread(target=ventilar, args=(VENTILACION_AUTO_MAX_SEG,), daemon=True).start()
    elif puede_apagar and encendido:
        print(f"[VENTILADOR] Temperatura {temperatura} °C, humedad {humedad} %: apagando")
        ventilador_parar.set()


def procesar_comando(datos):
    global ultimo_riego_manual
    accion = datos.get("accion")
    if accion == "regar":
        ahora = time.time()
        if ahora - ultimo_riego_manual < ESPERA_MANUAL_SEG:
            print(f"[MANUAL] Riego omitido: espera {ESPERA_MANUAL_SEG} s entre riegos manuales")
            return
        ultimo_riego_manual = ahora
        regar(None, origen="manual")
    elif accion == "ventilar":
        ventilar(VENTILACION_MANUAL_SEG)
    elif accion == "ventilador_off":
        ventilador_parar.set()
    else:
        print(f"[MANUAL] Comando desconocido: {accion}")


# ---------- MQTT ----------

def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe(TOPIC_SENSORES)
    client.subscribe(TOPIC_COMANDOS)
    print("[MQTT] Conectado y suscrito a sensores y comandos")


def on_message(client, userdata, msg):
    try:
        datos = json.loads(msg.payload.decode())
    except (ValueError, UnicodeDecodeError):
        return

    if msg.topic == TOPIC_COMANDOS:
        # Se ejecuta en otro hilo para no bloquear la recepción de sensores
        threading.Thread(target=procesar_comando, args=(datos,), daemon=True).start()
        return

    with lock:
        estado["sensores"] = datos
    registrar_medicion(datos)

    controlar_ventilador(datos)

    humedad = datos.get("humedad-suelo")
    if humedad is None or humedad >= UMBRAL_SUELO:
        return

    with lock:
        sin_confirmar = not estado["menta_confirmada"]
    if sin_confirmar:
        print(f"[RIEGO] Omitido ({humedad} %): menta no confirmada")
        return

    ok, motivo = puede_regar(time.time())
    if ok:
        regar(humedad)
    else:
        print(f"[RIEGO] Omitido ({humedad} %): {motivo}")


# ---------- STREAM ----------

def generar_stream():
    while True:
        with lock:
            frame = estado["frame"]
            planta = estado["planta"]
            conf = estado["confianza"]
            estado_confiable = estado["confiable"]
            sensores = estado["sensores"]
            bomba_estado = estado["bomba"]
            ventilador_estado = estado["ventilador"]
        if frame is None:
            time.sleep(0.2)
            continue
        vista = frame.copy()
        marca = "" if estado_confiable else " (dudosa)"
        lineas = [f"{planta} {conf:.1f}%{marca}"]
        for i, texto in enumerate(lineas):
            cv2.putText(vista, texto, (10, 30 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        ok, jpg = cv2.imencode(".jpg", vista, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n")
        time.sleep(0.2)


@app.route("/stream")
def stream():
    return Response(generar_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/")
def inicio():
    return "Sistema del invernadero. Stream en /stream"


# ---------- ARRANQUE ----------

if __name__ == "__main__":
    threading.Thread(target=leer_camara, daemon=True).start()

    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    detalles_in = interpreter.get_input_details()
    detalles_out = interpreter.get_output_details()
    etiquetas = cargar_etiquetas()

    cliente = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    cliente.on_connect = on_connect
    cliente.on_message = on_message
    cliente.connect(BROKER, PUERTO_BROKER)
    cliente.loop_start()
    publicar_actuadores()

    threading.Thread(
        target=hilo_clasificacion,
        args=(interpreter, detalles_in, detalles_out, etiquetas),
        daemon=True,
    ).start()

    print(f"Sistema activo. Stream en http://<IP>:{PUERTO_WEB}/stream")
    try:
        app.run(host="0.0.0.0", port=PUERTO_WEB, threaded=True)
    finally:
        bomba.off()
        bomba.close()
        ventilador_parar.set()
        ventilador.off()
        ventilador.close()
        cliente.loop_stop()

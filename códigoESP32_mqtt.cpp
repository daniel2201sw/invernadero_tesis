#include <WiFi.h>
#include <PubSubClient.h>
#include <DHT.h>

// === CREDENCIALES WI-FI ===
const char* ssid = "*******";
const char* password = "*******";

// === BROKER MQTT (Mosquitto en la Raspberry Pi) ===
const char* MQTT_BROKER = "*******";
const int MQTT_PORT = 1883;
const char* MQTT_TOPIC = "invernadero/sensores";
const char* MQTT_CLIENT_ID = "esp32-invernadero";

// === CONFIGURACIÓN DE PINES (TODOS A 3.3V) ===
#define DHTPIN 4          // Pin digital del DHT22
#define DHTTYPE DHT22
#define PIN_SUELO 34      // Pin analógico ADC1 para sensor de humedad de suelo
#define PIN_UV 35         // Pin analógico ADC1 para sensor GUVA-S12SD
#define PIN_ALIM_SUELO 25 // Alimenta el sensor de suelo solo durante la lectura

DHT dht(DHTPIN, DHTTYPE);
WiFiClient espClient;
PubSubClient mqtt(espClient);

// Valores de calibración del sensor de suelo (ajustables según lectura en seco/agua)
const int VALOR_SECO = 4095;
const int VALOR_MOJADO = 1500;

void conectarWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(ssid, password);
  Serial.print("Conectando a WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\nWiFi conectado. IP: " + WiFi.localIP().toString());
}

void conectarMQTT() {
  while (!mqtt.connected()) {
    Serial.print("Conectando a MQTT...");
    if (mqtt.connect(MQTT_CLIENT_ID)) {
      Serial.println("OK");
    } else {
      Serial.printf("fallo, rc=%d. Reintento en 3 s\n", mqtt.state());
      delay(3000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  dht.begin();
  pinMode(PIN_ALIM_SUELO, OUTPUT);
  digitalWrite(PIN_ALIM_SUELO, LOW);
  conectarWiFi();
  mqtt.setServer(MQTT_BROKER, MQTT_PORT);
}

void loop() {
  if (WiFi.status() != WL_CONNECTED) conectarWiFi();
  if (!mqtt.connected()) conectarMQTT();
  mqtt.loop();

  // 1. Temperatura y humedad ambiental
  float temp = dht.readTemperature();
  float humAmb = dht.readHumidity();

  if (isnan(temp) || isnan(humAmb)) {
    Serial.println("Error leyendo el sensor DHT22");
    delay(2000);
    return;
  }

  // 2. Humedad de suelo (0 % a 100 %)
  digitalWrite(PIN_ALIM_SUELO, HIGH); // Energiza el sensor solo para leer
  delay(500);                          // Tiempo de estabilización (ajustable)
  int lecturaSuelo = analogRead(PIN_SUELO);
  digitalWrite(PIN_ALIM_SUELO, LOW);  // Apaga el sensor para evitar corrosión
  Serial.printf("Suelo crudo: %d\n", lecturaSuelo);
  float humSuelo = map(lecturaSuelo, VALOR_SECO, VALOR_MOJADO, 0, 100);
  humSuelo = constrain(humSuelo, 0, 100);

  // 3. Índice UV (GUVA-S12SD alimentado a 3.3 V)
  int lecturaUV = analogRead(PIN_UV);
  float voltajeUV = (lecturaUV / 4095.0) * 3.3;
  float indiceUV = voltajeUV / 0.1;   // Conversión lineal aproximada (no calibrada)
  if (indiceUV < 0.2) indiceUV = 0.0; // Filtrar ruido base en oscuridad

  Serial.printf("Temp: %.1f°C | HumAmb: %.1f%% | HumSuelo: %.1f%% | UV: %.1f\n",
                temp, humAmb, humSuelo, indiceUV);

  // 4. Publicación MQTT en formato JSON
  String payload = "{";
  payload += "\"temperatura\":" + String(temp, 1) + ",";
  payload += "\"humedad-ambiental\":" + String(humAmb, 1) + ",";
  payload += "\"humedad-suelo\":" + String(humSuelo, 1) + ",";
  payload += "\"indice-uv\":" + String(indiceUV, 1);
  payload += "}";

  if (mqtt.publish(MQTT_TOPIC, payload.c_str())) {
    Serial.println("Publicado: " + payload);
  } else {
    Serial.println("Fallo al publicar");
  }

  delay(5000); // Envío cada 5 segundos
}

#include <ESP8266WiFi.h>
#include <FirebaseESP8266.h>
#include <DHT.h>

// ----------------------
// WiFi Credentials
// ----------------------
#define WIFI_SSID "AndroidAP_1446"
#define WIFI_PASSWORD "Nivvi123"

// ----------------------
// Firebase Credentials
// ----------------------
#define FIREBASE_HOST "soil-recommendation-default-rtdb.asia-southeast1.firebasedatabase.app"
#define FIREBASE_AUTH "tDlBKOa3u6sRYOLf31WbEllxciWscrJgFLIHxbi1"

// Firebase objects
FirebaseData fbdo;
FirebaseAuth auth;
FirebaseConfig config;

// ----------------------
// Sensor Pins
// ----------------------
#define SOIL_MOISTURE_PIN A0   // Analog soil moisture sensor
#define DHTPIN D2              // DHT sensor pin
#define DHTTYPE DHT11          // Change to DHT22 if needed

DHT dht(DHTPIN, DHTTYPE);

// ----------------------
// Setup
// ----------------------
void setup() {
  Serial.begin(115200);

  // Connect to WiFi
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print(".");
  }
  Serial.println("\n✅ WiFi Connected!");
  Serial.print("IP Address: ");
  Serial.println(WiFi.localIP());

  // Firebase config
  config.host = FIREBASE_HOST;
  config.signer.tokens.legacy_token = FIREBASE_AUTH;

  Firebase.begin(&config, &auth);
  Firebase.reconnectWiFi(true);

  dht.begin();
}

// ----------------------
// Main Loop
// ----------------------
void loop() {
  // --- Soil Moisture Reading ---
  int soilValue = analogRead(SOIL_MOISTURE_PIN);
  int soilPercent = map(soilValue, 1023, 0, 0, 100); // Convert to %

  // --- DHT Sensor Readings ---
  float temp = dht.readTemperature();
  float hum = dht.readHumidity();

  // --- Timestamp ---
  unsigned long timestamp = millis() / 1000; // seconds since boot
  // (You can replace with RTC or NTP for real UNIX time)

  // Debugging output
  Serial.println("---------");
  Serial.print("Soil Moisture: "); Serial.print(soilPercent); Serial.println("%");
  Serial.print("Temperature: "); Serial.print(temp); Serial.println(" °C");
  Serial.print("Humidity: "); Serial.print(hum); Serial.println(" %");
  Serial.print("Timestamp: "); Serial.println(timestamp);

  // --- Create JSON Object ---
  FirebaseJson json;
  json.set("soil_moisture", soilPercent);
  json.set("temperature", temp);
  json.set("humidity", hum);
  json.set("timestamp", (int)timestamp);

  // Device unique ID
  String deviceID = String(ESP.getChipId());

  // Path: /devices/{chip_id}/readings
  String basePath = "/devices/" + deviceID + "/readings";

  // --- Push to Firebase ---
  if (Firebase.pushJSON(fbdo, basePath + "/readings", json)) {
    Serial.println("✅ Data pushed successfully!");
  } else {
    Serial.println("❌ Push failed: " + fbdo.errorReason());
  }

  // Wait 10s before next reading
  delay(10000);
}

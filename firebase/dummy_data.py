import time
import random
import firebase_admin
from firebase_admin import credentials, db

# --------------------
# Firebase Setup
# --------------------
cred = credentials.Certificate("serviceAccountKey.json")  # your Firebase service account key file
firebase_admin.initialize_app(cred, {
    "databaseURL": "https://soil-recommendation-default-rtdb.asia-southeast1.firebasedatabase.app"
})

DEVICE_ID = "5550064"  # Use the same device id you set in Streamlit
REF_PATH = f"/devices/{DEVICE_ID}/readings"

ref = db.reference(REF_PATH)

# --------------------
# Push dummy readings
# --------------------
for i in range(100):
    dummy_data = {
        "temperature": round(random.uniform(20, 35), 2),
        "humidity": round(random.uniform(40, 90), 2),
        "soil_moisture": round(random.uniform(10, 60), 2),
        "timestamp": int(time.time())  # Unix timestamp
    }
    ref.push(dummy_data)  # push() creates unique IDs so data won't overwrite
    print("Uploaded:", dummy_data)
    time.sleep(1)  # optional delay

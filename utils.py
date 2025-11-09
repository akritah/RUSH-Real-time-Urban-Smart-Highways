# utils.py
import os
import joblib
import requests
from dotenv import load_dotenv
from twilio.rest import Client
import pandas as pd
import numpy as np
from datetime import datetime

# Load environment variables
load_dotenv()

MODEL_PATH = os.path.join('models', 'traffic_model.pkl')
MODEL = None

# Environment vars
THRESH = float(os.getenv('ALERT_THRESHOLD', 0.8))
OPENWEATHER_KEY = os.getenv('OPENWEATHER_API_KEY')
TWILIO_SID = os.getenv('TWILIO_ACCOUNT_SID')
TWILIO_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
TWILIO_FROM = os.getenv('TWILIO_PHONE_NUMBER')
ALERT_TO = os.getenv('ALERT_RECIPIENT_PHONE')


# ---------------------------
# MODEL HANDLING
# ---------------------------
def load_model():
    """Loads and caches the ML model."""
    global MODEL
    if MODEL is None:
        MODEL = joblib.load(MODEL_PATH)
    return MODEL


# ---------------------------
# WEATHER FETCH
# ---------------------------
def fetch_weather(lat, lon):
    """Fetch current weather from OpenWeather API."""
    if not OPENWEATHER_KEY:
        return None
    url = f'https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={OPENWEATHER_KEY}&units=metric'
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            # Parse common fields we use in dataset
            weather_main = None
            try:
                weather_main = data.get('weather', [])[0].get('main')
            except Exception:
                weather_main = None
            main = data.get('main', {})
            wind = data.get('wind', {})
            rain = data.get('rain', {})
            precipitation = 0.0
            # OpenWeather may provide rain in '1h' or '3h'
            if isinstance(rain, dict):
                precipitation = float(rain.get('1h') or rain.get('3h') or 0.0)

            return {
                'weather_conditions': weather_main,
                'temperature': main.get('temp'),
                'humidity': main.get('humidity'),
                'wind_speed': wind.get('speed'),
                'precipitation': precipitation,
            }
    except Exception as e:
        print("Weather API error:", e)
    return None


# ---------------------------
# PREDICTION
# ---------------------------
def predict_from_live(
    avg_speed,
    vehicle_count,
    hour,
    dayofweek,
    is_peak,
    weather_conditions=None,
    road_type=None,
    vehicle_type=None,
    temperature=None,
    humidity=None,
    wind_speed=None,
    precipitation=None,
    population_density=None,
):
    """Predict congestion probability using model if available, else heuristic fallback.

    Accepts the main features present in the dataset and returns a probability (0-1).
    """
    # Build input DataFrame with sensible column names that match training data.
    cols = [
        'avg_speed', 'vehicle_count', 'hour', 'dayofweek', 'is_peak',
        'weather_conditions', 'road_type', 'vehicle_type',
        'temperature', 'humidity', 'wind_speed', 'precipitation', 'population_density'
    ]

    X = pd.DataFrame([[
        avg_speed, vehicle_count, hour, dayofweek, int(bool(is_peak)),
        weather_conditions, road_type, vehicle_type,
        temperature, humidity, wind_speed, precipitation, population_density
    ]], columns=cols)

    # Try model prediction if model file exists and supports predict_proba
    try:
        model = load_model()
        if hasattr(model, 'predict_proba'):
            prob = float(model.predict_proba(X)[0][1])
        else:
            prob = float(model.predict(X)[0])
        # Guard bounds
        prob = max(0.0, min(1.0, prob))
        return prob
    except Exception as e:
        # Fallback heuristic if model not available or errors
        # We'll compute a weighted risk score based on common-sense weights
        score = 0.1

        # speed: lower avg_speed -> higher risk
        if avg_speed is not None:
            try:
                score += max(0, (60 - float(avg_speed)) / 120) * 0.35
            except Exception:
                pass

        # vehicle_count increases risk
        if vehicle_count is not None:
            try:
                score += min(1.0, float(vehicle_count) / 1000) * 0.25
            except Exception:
                pass

        # weather effects
        if weather_conditions:
            wc = str(weather_conditions).lower()
            if 'rain' in wc or 'storm' in wc or 'snow' in wc:
                score += 0.15
            elif 'cloud' in wc:
                score += 0.05

        # precipitation
        if precipitation:
            try:
                score += min(1.0, float(precipitation) / 10) * 0.1
            except Exception:
                pass

        # road type: city streets and residential more prone to localized congestion
        if road_type:
            rt = str(road_type).lower()
            if 'city' in rt or 'street' in rt or 'residential' in rt:
                score += 0.08
            elif 'highway' in rt:
                score += 0.02

        # population density
        if population_density is not None:
            try:
                score += min(1.0, float(population_density) / 10000) * 0.15
            except Exception:
                pass

        # hour/day peak: simple rule for rush hours
        try:
            if int(hour) in range(7,10) or int(hour) in range(16,19):
                score += 0.12
        except Exception:
            pass

        # normalize to 0-1
        prob = max(0.0, min(1.0, score))
        return prob


# ---------------------------
# ALERTING
# ---------------------------
def send_sms(message):
    """Send SMS using Twilio API."""
    if not (TWILIO_SID and TWILIO_TOKEN and TWILIO_FROM and ALERT_TO):
        print('Twilio not configured. Skipping SMS.')
        return False
    try:
        client = Client(TWILIO_SID, TWILIO_TOKEN)
        msg = client.messages.create(body=message, from_=TWILIO_FROM, to=ALERT_TO)
        print('SMS sent:', msg.sid)
        return True
    except Exception as e:
        print('SMS failed:', e)
        return False


# ---------------------------
# ALERT LOGGING (THIS IS THE MISSING FUNCTION)
# ---------------------------
def log_alert(location_name, lat, lon, prob):
    """Log alert data to alerts_log.csv."""
    row = {
        'location': location_name,
        'lat': lat,
        'lon': lon,
        'probability': prob
    }
    df = pd.DataFrame([row])
    file = 'alerts_log.csv'
    if not os.path.exists(file):
        df.to_csv(file, index=False)
    else:
        # Ensure existing file has a header; if not, attempt to repair by reading without header
        try:
            with open(file, 'r', encoding='utf-8') as f:
                first_line = f.readline().strip()
        except Exception:
            first_line = ''

        if first_line and ('location' in first_line.lower() and 'lat' in first_line.lower()):
            df.to_csv(file, mode='a', header=False, index=False)
        else:
            # existing file likely has no header — try to read and reconstruct
            try:
                existing = pd.read_csv(file, header=None)
                if existing.shape[1] >= 4:
                    existing = existing.iloc[:, :4]
                    existing.columns = ['location', 'lat', 'lon', 'probability']
                    combined = pd.concat([existing, df], ignore_index=True)
                    combined.to_csv(file, index=False)
                else:
                    # fallback: overwrite with header + current content
                    with open(file, 'w', encoding='utf-8') as f:
                        f.write('location,lat,lon,probability\n')
                    df.to_csv(file, mode='a', header=False, index=False)
            except Exception:
                # if repair fails, overwrite file with a fresh header and this row
                with open(file, 'w', encoding='utf-8') as f:
                    f.write('location,lat,lon,probability\n')
                df.to_csv(file, mode='a', header=False, index=False)
    print("Logged alert for:", location_name)


def get_dataset_unique_values(dataset_path=os.path.join('data', 'urban_mobility_data_past_year.csv')):
    """Return unique values for categorical fields used by the UI.

    Returns a dict with keys: weather_conditions, road_type, vehicle_type.
    """
    try:
        df = pd.read_csv(dataset_path, usecols=['weather_conditions', 'road_type', 'vehicle_type'])
        return {
            'weather_conditions': sorted(df['weather_conditions'].dropna().unique().tolist()),
            'road_type': sorted(df['road_type'].dropna().unique().tolist()),
            'vehicle_type': sorted(df['vehicle_type'].dropna().unique().tolist()),
        }
    except Exception as e:
        print('Could not read dataset to infer uniques:', e)
        # Provide reasonable defaults
        return {
            'weather_conditions': ['Clear', 'Cloudy', 'Rainy', 'Snow'],
            'road_type': ['Highway', 'City Street', 'Residential'],
            'vehicle_type': ['Car', 'Bus', 'Bicycle', 'Motorcycle']
        }

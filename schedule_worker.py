"""A lightweight scheduler to poll live data and trigger alerts.
Run in background or via a process manager.
"""
from apscheduler.schedulers.blocking import BlockingScheduler
from utils import fetch_weather, predict_from_live, send_sms, log_alert
import os
from dotenv import load_dotenv
import random


load_dotenv()
DEFAULT_LAT = float(os.getenv('DEFAULT_LAT', 28.6139))
DEFAULT_LON = float(os.getenv('DEFAULT_LON', 77.2090))
THRESH = float(os.getenv('ALERT_THRESHOLD', 0.8))


# Replace below with actual API-based retrieval of live speed and counts.
# For demo, we randomly sample values or read from a live feed.


def poll_and_alert():
	# example: fetch weather (optional)
	w = fetch_weather(DEFAULT_LAT, DEFAULT_LON)

	# Demo: get simulated live metrics (replace with Google Maps or other API)
	avg_speed = random.uniform(5, 45)
	vehicle_count = random.randint(20, 400)
	from datetime import datetime
	now = datetime.now()
	hour = now.hour
	dayofweek = now.weekday()
	is_peak = hour in list(range(7, 11)) + list(range(17, 21))

	prob = predict_from_live(avg_speed, vehicle_count, hour, dayofweek, is_peak)
	print('Predicted prob', prob)
	if prob >= THRESH:
		message = f"🚨 Traffic congestion predicted at lat:{DEFAULT_LAT} lon:{DEFAULT_LON} — P={prob:.2f}"
		sent = send_sms(message)
		log_alert('Default Location', DEFAULT_LAT, DEFAULT_LON, prob)


if __name__ == '__main__':
	sched = BlockingScheduler()
	sched.add_job(poll_and_alert, 'interval', minutes=5)
	print('Scheduler started. Polling every 5 minutes...')
	sched.start()
"""Streamlit app: app.py
Shows live map, predicted heatmap and alerts log.
"""
import streamlit as st
from streamlit_folium import st_folium
import folium
import pandas as pd
from utils import (
	fetch_weather,
	predict_from_live,
	log_alert,
	get_dataset_unique_values,
	send_sms,
)
import streamlit.components.v1 as components
from dotenv import load_dotenv
import os
from typing import Optional
from pathlib import Path


load_dotenv()
DEFAULT_LAT = float(os.getenv('DEFAULT_LAT', 28.6139))
DEFAULT_LON = float(os.getenv('DEFAULT_LON', 77.2090))
THRESH = float(os.getenv('ALERT_THRESHOLD', 0.8))


st.set_page_config(layout='wide', page_title='Smart Traffic Predictor')


st.title('🚦 Smart Traffic Congestion Predictor')

# Sidebar: page selector
page = st.sidebar.radio('Page', ['Map', 'Alerts', 'About'])

ALERTS_FILE = Path('alerts_log.csv')


def load_alerts() -> pd.DataFrame:
	if not ALERTS_FILE.exists():
		return pd.DataFrame()

	# Try reading with headers first
	try:
		df = pd.read_csv(ALERTS_FILE)
	except Exception:
		# fallback to empty
		return pd.DataFrame()

	# If the file was written without headers (common if earlier writes used wrong mode),
	# pandas will treat the first row as headers (which will be numeric-like). Detect that.
	cols = [str(c).lower() for c in df.columns]
	if not any(('prob' in c or 'location' in c or 'lat' in c) for c in cols):
		# assume no header: re-read and assign expected names
		try:
			df = pd.read_csv(ALERTS_FILE, header=None)
			# if 4 columns assume: location, lat, lon, probability
			if df.shape[1] >= 4:
				df = df.iloc[:, :4]
				df.columns = ['location', 'lat', 'lon', 'probability']
			else:
				# nothing sensible
				return pd.DataFrame()
		except Exception:
			return pd.DataFrame()

	# Coerce types where possible
	for col in ['lat', 'lon', 'probability']:
		if col in df.columns:
			df[col] = pd.to_numeric(df[col], errors='coerce')

	return df



def show_browser_notification(title: str, body: str, timeout: int = 5000):
	"""Use the browser Notification API to show a popup notification.

	This injects JS that requests permission and shows the notification.
	"""
	# Build JS without f-string brace-escaping complexity
	js = """
	<script>
	(function(){
	  function show(){
	    try{
	      var n = new Notification("___TITLE___", { body: "___BODY___" });
	      setTimeout(function(){ n.close(); }, ___TIMEOUT___);
	    }catch(e){console.warn('Notification failed', e)}
	  }
	  if (Notification && Notification.permission === 'granted') { show(); }
	  else if (Notification && Notification.permission !== 'denied') {
	    Notification.requestPermission().then(function(p){ if(p==='granted') show(); });
	  }
	})();
	</script>
	"""
	# escape quotes in title/body
	safe_title = title.replace('"', '\\"')
	safe_body = body.replace('"', '\\"')
	js = js.replace('___TITLE___', safe_title).replace('___BODY___', safe_body).replace('___TIMEOUT___', str(timeout))
	components.html(js, height=0)


col1, col2 = st.columns([2,1])


if page == 'Map':
	with col1:
		st.subheader('Live Map')
		m = folium.Map(location=[DEFAULT_LAT, DEFAULT_LON], zoom_start=12)

		# For demo: load a few example points (replace with real coords & predictions)
		sample_points = [
			{'name':'Point A', 'lat':DEFAULT_LAT+0.02, 'lon':DEFAULT_LON+0.02, 'prob':0.25},
			{'name':'Point B', 'lat':DEFAULT_LAT-0.03, 'lon':DEFAULT_LON-0.02, 'prob':0.85},
			{'name':'Point C', 'lat':DEFAULT_LAT+0.04, 'lon':DEFAULT_LON-0.03, 'prob':0.6},
		]

		from folium.plugins import HeatMap
		heat_data = [[p['lat'], p['lon'], p['prob']] for p in sample_points]
		HeatMap(heat_data, radius=25, blur=15).add_to(m)

		# markers
		for p in sample_points:
			folium.CircleMarker([p['lat'], p['lon']], radius=8,
				color='red' if p['prob']>THRESH else 'green',
				fill=True, popup=f"{p['name']} P={p['prob']:.2f}").add_to(m)

		# Optionally overlay heatmap from alerts log
		show_alerts_heatmap = st.checkbox('Overlay alerts heatmap (from alerts_log.csv)', value=True)
		if show_alerts_heatmap and ALERTS_FILE.exists():
			try:
				alerts_df = load_alerts()
				if not alerts_df.empty and {'lat','lon','probability'}.issubset(set(alerts_df.columns)):
					alert_heat = [[r['lat'], r['lon'], float(r['probability'])] for _, r in alerts_df.iterrows()]
					HeatMap(alert_heat, radius=30, blur=20).add_to(m)
			except Exception as e:
				st.warning(f"Could not add alerts heatmap: {e}")

		st_folium(m, width=800, height=600)
 

	with col2:
		st.subheader('Controls & Live Predict')

		# Load dataset uniques for select boxes
		uniques = get_dataset_unique_values()

		with st.form('predict_form'):
			lat = st.number_input('Latitude', value=DEFAULT_LAT)
			lon = st.number_input('Longitude', value=DEFAULT_LON)
			avg_speed = st.slider('Avg Speed (km/h)', 0.0, 120.0, 25.0)
			vehicle_count = st.number_input('Vehicle Count (est)', value=150)
            
			col_a, col_b = st.columns(2)
			with col_a:
				weather_conditions = st.selectbox('Weather', options=uniques.get('weather_conditions', []))
				road_type = st.selectbox('Road Type', options=uniques.get('road_type', []))
				vehicle_type = st.selectbox('Vehicle Type', options=uniques.get('vehicle_type', []))
			with col_b:
				temperature = st.slider('Temperature (°C)', -30.0, 50.0, 25.0)
				humidity = st.slider('Humidity (%)', 0.0, 100.0, 50.0)
				wind_speed = st.slider('Wind Speed (m/s)', 0.0, 40.0, 5.0)
				precipitation = st.slider('Precipitation (mm)', 0.0, 50.0, 0.0)
			population_density = st.number_input('Population density (people/km²)', value=2000.0)

			use_live_weather = st.checkbox('Try fetch live weather for location', value=False)
			if use_live_weather:
				w = fetch_weather(lat, lon)
				if w:
					# Overwrite fields if available
					weather_conditions = w.get('weather_conditions') or weather_conditions
					temperature = w.get('temperature') or temperature
					humidity = w.get('humidity') or humidity
					wind_speed = w.get('wind_speed') or wind_speed
					precipitation = w.get('precipitation') or precipitation

			submit = st.form_submit_button('Predict')

		if 'submit' in locals() and submit:
			# infer hour/dayofweek from local time
			now = pd.to_datetime('now')
			hour = int(now.hour)
			dayofweek = int(now.dayofweek)
			is_peak = hour in list(range(7,10)) + list(range(16,19))

			prob = predict_from_live(
				avg_speed=avg_speed,
				vehicle_count=vehicle_count,
				hour=hour,
				dayofweek=dayofweek,
				is_peak=is_peak,
				weather_conditions=weather_conditions,
				road_type=road_type,
				vehicle_type=vehicle_type,
				temperature=temperature,
				humidity=humidity,
				wind_speed=wind_speed,
				precipitation=precipitation,
				population_density=population_density,
			)

			# Show result with clearer UX
			if prob >= THRESH:
				st.warning(f"🚨 High congestion risk! (P={prob:.2f})")
				# browser notification for immediate attention
				show_browser_notification('High congestion risk', f'Location: {lat:.4f},{lon:.4f} P={prob:.2f}')
				# Log and optionally send SMS
				log_alert('LivePoint', lat, lon, prob)
				send_sms(f'ALERT: High congestion at ({lat},{lon}) P={prob:.2f}')
			else:
				st.success(f"Low congestion risk. (P={prob:.2f})")

			# Update map: add marker for the prediction
			folium.CircleMarker([lat, lon], radius=10,
				color='red' if prob>THRESH else 'green',
				fill=True, popup=f"Prediction P={prob:.2f}").add_to(m)

			# Also add a small popup card with breakdown
			folium.map.Popup(f"P={prob:.2f}<br>Weather={weather_conditions}<br>Road={road_type}")

		# Re-render map after potential update
		st_folium(m, width=800, height=600)

elif page == 'Alerts':
	st.header('Alerts Log')
	alerts_df = load_alerts()
	if alerts_df.empty:
		st.info('No alerts logged yet.')
	else:
		# Some older logs may not have the exact 'probability' column name.
		display_df = alerts_df
		if 'probability' in alerts_df.columns:
			display_df = alerts_df.sort_values(by='probability', ascending=False)
		else:
			# attempt to find a column with 'prob' in its name (case-insensitive)
			prob_col = None
			for c in alerts_df.columns:
				if 'prob' in c.lower():
					prob_col = c
					break
			if prob_col:
				try:
					display_df = alerts_df.sort_values(by=prob_col, ascending=False)
				except Exception:
					display_df = alerts_df
		st.dataframe(display_df)
		csv = alerts_df.to_csv(index=False).encode('utf-8')
		st.download_button('Download alerts CSV', csv, file_name='alerts_log.csv', mime='text/csv')
		if st.button('Clear alerts log'):
			try:
				ALERTS_FILE.unlink()
				st.success('Alerts log cleared.')
			except Exception as e:
				st.error(f'Could not clear alerts file: {e}')

else:
	st.header('About')
	st.markdown('Smart Traffic Predictor — map, live predictions, alerts and heatmap overlay.')
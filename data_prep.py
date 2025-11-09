"""data_prep.py
Load dataset, clean, feature engineer and save preprocessed file for training.
"""
import os
import pandas as pd
import numpy as np


DATA_PATH = os.path.join('data', 'urban_mobility_data_past_year.csv')
PREP_PATH = os.path.join('data', 'preprocessed.csv')


def load_data(path=DATA_PATH):
	df = pd.read_csv(path)
	return df


def basic_clean(df):
	# example expectations: timestamp, latitude, longitude, avg_speed, vehicle_count
	df = df.copy()
	df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
	df = df.dropna(subset=['timestamp'])
	# Fill numeric gaps
	for col in ['avg_speed', 'vehicle_count']:
		if col in df.columns:
			df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median())
	return df


def feature_engineer(df):
	df = df.copy()
	df['hour'] = df['timestamp'].dt.hour
	df['dayofweek'] = df['timestamp'].dt.dayofweek
	df['is_peak'] = df['hour'].isin(list(range(7,11)) + list(range(17,21))).astype(int)
	# Simple congestion target: low speed or very high vehicle count
	if 'avg_speed' in df.columns and 'vehicle_count' in df.columns:
		df['congested'] = ((df['avg_speed'] < 15) | (df['vehicle_count'] > df['vehicle_count'].quantile(0.9))).astype(int)
	else:
		raise ValueError('Required columns missing; inspect CSV')
	return df


if __name__ == '__main__':
	df = load_data()
	df = basic_clean(df)
	df = feature_engineer(df)
	df.to_csv(PREP_PATH, index=False)
	print('Saved preprocessed to', PREP_PATH)
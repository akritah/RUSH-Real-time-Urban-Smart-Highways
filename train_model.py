"""train_model.py
Train an XGBoost classifier and save model to models/traffic_model.pkl
"""
import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from xgboost import XGBClassifier


PREP_PATH = os.path.join('data', 'preprocessed.csv')
MODEL_PATH = os.path.join('models', 'traffic_model.pkl')


FEATURES = ['avg_speed', 'vehicle_count', 'hour', 'dayofweek', 'is_peak']
TARGET = 'congested'


def train():
	df = pd.read_csv(PREP_PATH)
	X = df[FEATURES]
	y = df[TARGET]
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


	model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', n_estimators=100, max_depth=6)
	model.fit(X_train, y_train)


	preds = model.predict(X_test)
	print('Accuracy:', accuracy_score(y_test, preds))
	print(classification_report(y_test, preds))


	os.makedirs('models', exist_ok=True)
	joblib.dump(model, MODEL_PATH)
	print('Saved model to', MODEL_PATH)


if __name__ == '__main__':
	train()
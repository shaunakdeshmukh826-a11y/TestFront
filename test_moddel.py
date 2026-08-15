import joblib

model = joblib.load("codeaid_complexity_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

print("Model loaded successfully!")
print("Number of features:", len(feature_columns))
print("Features:", feature_columns)
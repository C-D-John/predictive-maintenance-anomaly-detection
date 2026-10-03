import joblib

features = joblib.load(
    "results/model_features.pkl"
)

print("Anzahl Features:", len(features))

for feature in features:
    print(feature)
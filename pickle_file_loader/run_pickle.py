import pickle
import pandas as pd

with open("models/homiq_model.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]

house = pd.DataFrame([{
    "area": 1500, "bedrooms": 3, "bathrooms": 2, "age": 30, "quality": 6,
    "basement_area": 1000, "garage_cars": 2, "lot_area": 9500, "neighborhood": "NAmes",
}], columns=bundle["features"])

print(f"Predicted price: ${model.predict(house)[0]:,.0f}")
print("Valid neighborhoods:", bundle["neighborhoods"])
print("Test metrics:", bundle["metrics"])
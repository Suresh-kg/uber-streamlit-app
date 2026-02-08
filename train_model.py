import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Dataset
data = {
    "trip_distance_km": [2.1,3.5,5.0,7.8,1.2,4.6,6.3,10.5,8.9,2.8,
                          3.0,5.5,9.2,11.0,1.8,4.0,6.8,12.3,7.0,2.5,
                          3.8,5.9,9.8,10.2,6.0],
    "trip_duration_min": [8,12,18,25,5,15,22,35,30,10,
                           11,20,32,40,7,14,24,45,26,9,
                           13,21,34,36,23],
    "surge_multiplier": [1.0,1.0,1.2,1.5,1.0,1.0,1.3,1.8,1.5,1.0,
                          1.1,1.2,1.6,2.0,1.0,1.0,1.4,2.2,1.3,1.0,
                          1.1,1.2,1.7,1.8,1.3],
    "fare_amount": [85,120,210,360,60,160,290,520,410,100,
                     115,235,450,600,75,145,315,720,330,95,
                     135,260,480,510,280]
}

df = pd.DataFrame(data)

X = df[["trip_distance_km", "trip_duration_min", "surge_multiplier"]]
y = df["fare_amount"]

model = LinearRegression()
model.fit(X, y)

# Save model
with open("uber_fare_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully")

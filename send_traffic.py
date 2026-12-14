import random
import httpx

base = {
    "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
}
for _ in range(60):
    tenure = random.randint(0, 72)
    monthly = round(random.uniform(20, 120), 2)
    customer = {**base, "tenure": tenure, "MonthlyCharges": monthly,
                "TotalCharges": round(tenure * monthly, 2)}
    httpx.post("http://localhost:8000/predict", json=customer)
print("done")


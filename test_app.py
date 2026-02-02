import requests
import json

url = 'http://127.0.0.1:6000/predict'

customer_data = {
    'gender': 1,
    'SeniorCitizen': 0,
    'Partner': 0,
    'Dependents': 0,
    'tenure': 12,
    'PhoneService': 1,
    'MultipleLines': 0,
    'InternetService': 1,
    'OnlineSecurity': 0,
    'OnlineBackup': 0,
    'DeviceProtection': 0,
    'TechSupport': 0,
    'StreamingTV': 1,
    'StreamingMovies': 1,
    'Contract': 0,
    'PaperlessBilling': 1,
    'PaymentMethod': 0,
    'MonthlyCharges': 85.5,
    'TotalCharges': 1020.0
}

print("📤 Göndərilən data:")
print(json.dumps(customer_data, indent=2))
print("\n" + "=" * 50 + "\n")

try:
    response = requests.post(url, json=customer_data)

    print(f"📊 Status Code: {response.status_code}")

    if response.status_code == 200:
        result = response.json()
        print("✅ Prediction uğurlu!\n")
        print(json.dumps(result, indent=2))
    else:
        print(f"❌ Xəta:")
        print(json.dumps(response.json(), indent=2))

except requests.exceptions.ConnectionError:
    print("❌ API işləmir!")
    print("Əvvəlcə 'python app.py' ilə API-ni işə salın.")
except Exception as e:
    print(f"❌ Xəta baş verdi: {str(e)}")
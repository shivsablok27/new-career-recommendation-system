import requests
import json

url = "http://127.0.0.1:8000/predict"

# Sample Payload: Data Science / AI Profile
payload = {
    "R": 0.3, "I": 0.95, "A": 0.4, "S": 0.3, "E": 0.4, "C": 0.8,
    "O": 0.85, "C2": 0.8, "E2": 0.3, "A2": 0.5, "N": 0.2,
    "Qpattern1": 5, "Qprobsolve1": 3, "Qmgmt1": 2,
    "Qpattern2": 5, "Qprobsolve2": 3, "Qmgmt2": 2,
    "chosenActivity": "Discovering hidden trends or logical patterns",
    "chosenProjWork": "Analyzing data to understand behaviour or predict outcomes",
    "chosenTeam": "Observation and analysis team",
    "freeText": "I am fascinated by using statistical methods to uncover hidden patterns in large datasets."
}

try:
    print(f"📡 Sending POST request to {url}...")
    response = requests.post(url, json=payload)
    
    if response.status_code == 200:
        print("\n✅ Success! Response Received:")
        print(json.dumps(response.json(), indent=2))
    else:
        print(f"\n❌ Error {response.status_code}:")
        print(response.text)
except Exception as e:
    print(f"\n❌ Connection Failed: {e}")

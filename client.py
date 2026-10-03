import requests
import json

# The API endpoint
url = "http://api:8000/predict"

# Data to be sent

num_engine=100

for i in range(1, num_engine+1):


    with open(f"data/test_data/test_engine_{i}.json", "r") as file:
        data = json.load(file)

    response = requests.post(url, json=data)

    print("Statuscode:", response.status_code)
    #print("Headers:", response.headers)
    print(f"Engine {i}")
    print("Answer:", response.json())
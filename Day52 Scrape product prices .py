import pandas as pd
import requests

print("---  Weather Data API Engine ---")
#  API Setup (Using a free testing endpoint - No key required for demo)
api_endpoint = "https://api.open-meteo.com/v1/forecast?latitude=13.0827&longitude=80.2707&current_weather=true"
# Send GET request
response = requests.get(api_endpoint)

# Main Condition check
if response.status_code == 200:
    json_data = response.json()
    current_weather = json_data['current_weather']
    weather_payload = [{
        "City": "Chennai",
        "Temperature_Celsius": int(round(current_weather['temperature'])),
        "WindSpeed_KMPH": int(round(current_weather['windspeed'])),
        "Weather_Code": int(current_weather['weathercode'])
    }]
    print("\n" + "="*50)
    print("json_data")
    print("="*50)
    print(weather_payload)

    df_weather = pd.DataFrame(weather_payload)
    print("\n" + "="*50)
    print(" Extracted Weather Matrix Baseline")
    print("="*50)
    print(df_weather)  

else:
    print("API Connection Error. Status Code:", response.status_code)
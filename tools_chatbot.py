import os, json, requests
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def get_weather(city: str) -> str:
    geo     = requests.get(f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1").json()
    lat,lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]
    weather = requests.get(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true").json()
    return f"Weather in {city}: {weather['current_weather']['temperature']}°C"

def calculator(expression: str) -> str:
    return str(eval(expression))

tools = [
    {"type":"function","function":{"name":"get_weather","description":"Get current weather for a given city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
    {"type":"function","function":{"name":"calculator","description":"Calculate a math expression like '1847 * 293'.","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}
]

tool_map = {"get_weather": get_weather, "calculator": calculator}

chat_history = []
print("Chatbot started. Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    chat_history.append({"role": "user", "content": user_input})
    response   = client.chat.completions.create(model="qwen/qwen3.6-27b", messages=chat_history, tools=tools)
    ai_message = response.choices[0].message

    if response.choices[0].finish_reason == "tool_calls":
        chat_history.append(ai_message)
        tool_name   = ai_message.tool_calls[0].function.name
        tool_args   = json.loads(ai_message.tool_calls[0].function.arguments)
        tool_result = tool_map[tool_name](**tool_args)
        chat_history.append({"role": "tool", "tool_call_id": ai_message.tool_calls[0].id, "content": tool_result})
        bot_reply = client.chat.completions.create(model="qwen/qwen3.6-27b", messages=chat_history, tools=tools).choices[0].message.content
    else:
        bot_reply = ai_message.content

    chat_history.append({"role": "assistant", "content": bot_reply})
    print("Bot:", bot_reply)
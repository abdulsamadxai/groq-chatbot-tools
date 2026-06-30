# 🛠️ Chatbot with Tools - Now it Can Actually Do Things

In the last guide we gave our chatbot memory. It can now remember the whole conversation. But it still has one big problem. It can only talk. It cannot do anything real.

This guide fixes that. We give the chatbot two tools. A calculator and a weather checker.

The big idea? You write a normal Python function. The AI decides when to call it.

---

## Table of Contents

1. [What is the problem we are fixing?](#what-is-the-problem-we-are-fixing)
2. [What is a tool exactly?](#what-is-a-tool-exactly)
3. [What changed from last time?](#what-changed-from-last-time)
4. [The full code](#the-full-code)
5. [Line by line what each part does](#line-by-line-what-each-part-does)
   - [Part 1 - Imports and setup](#part-1---imports-and-setup)
   - [Part 2 - The two tool functions](#part-2---the-two-tool-functions)
   - [Part 3 - The tools list](#part-3---the-tools-list)
   - [Part 4 - The tool map](#part-4---the-tool-map)
   - [Part 5 - The chatbot loop](#part-5---the-chatbot-loop)
   - [Part 6 - Did the AI want a tool?](#part-6---did-the-ai-want-a-tool)
   - [Part 7 - Run the tool and get the final reply](#part-7---run-the-tool-and-get-the-final-reply)
6. [How tools actually work](#how-tools-actually-work)
7. [How it all flows](#how-it-all-flows)
8. [Word List](#word-list)

---

## What is the problem we are fixing?

The old chatbot could only talk. It guessed at things it did not know.

```mermaid
flowchart TD
    A["❌ Old chatbot - no tools"]:::label

    A1["You: What is 1847 x 293?"]:::blue --> B1["Bot: I think it is around 541,000\nbut I could be wrong 🤔"]:::red
    A2["You: Weather in Islamabad?"]:::blue --> B2["Bot: I don't know\nI have no way to check 🤷"]:::red

    classDef label fill:#3a0f0f,stroke:#ef4444,color:#fca5a5,font-weight:bold
    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef red fill:#3a0f0f,stroke:#ef4444,color:#fca5a5
```

The new chatbot calls real Python functions and gives real answers.

```mermaid
flowchart TD
    A["✅ New chatbot - with tools"]:::label

    A1["You: What is 1847 x 293?"]:::blue --> B1["Bot: calls calculator ➜ 541,171 ✅"]:::green
    A2["You: Weather in Islamabad?"]:::blue --> B2["Bot: calls weather ➜ 34°C ✅"]:::green

    classDef label fill:#1a3a2a,stroke:#34d399,color:#6ee7b7,font-weight:bold
    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
```

---

## What is a tool exactly?

A tool is just a normal Python function. Nothing magic about it.

The only extra thing you do is write a description of what it does in plain English. The AI reads this description and decides on its own when to call the function.

```mermaid
flowchart LR
    A["🧠 AI reads your message"]:::blue --> B{"Does this\nneed a tool?"}:::teal
    B -->|no| C["🗣️ AI replies normally"]:::green
    B -->|yes| D["🛠️ AI picks the right tool\nand tells us to call it"]:::purple
    D --> E["📥 We run the function\nand send result back"]:::teal
    E --> F["🗣️ AI uses result\nin its reply"]:::green

    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef purple fill:#2d1b4e,stroke:#8b5cf6,color:#c4b5fd
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
```

You never call the tool yourself. The AI tells you when to call it and with what input.

---

## What changed from last time?

Only 4 things are new. Everything else is exactly the same as the memory chatbot.

| What | Old code | New code |
|------|----------|----------|
| Tool functions | did not exist | 2 plain Python functions written |
| Tools list | did not exist | `tools = [...]` describes them to the AI |
| Tool map | did not exist | `tool_map = {...}` lets us call functions by name |
| API call | just `messages` | `messages` and `tools` both sent |

---

## The full code

```python
import os, json, requests
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# TOOL FUNCTIONS

def get_weather(city: str) -> str:
    geo     = requests.get(f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1").json()
    lat,lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]
    weather = requests.get(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true").json()
    return f"Weather in {city}: {weather['current_weather']['temperature']}°C"

def calculator(expression: str) -> str:
    return str(eval(expression))

# TOOLS LIST

tools = [
    {"type":"function","function":{"name":"get_weather","description":"Get current weather for a given city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
    {"type":"function","function":{"name":"calculator","description":"Calculate a math expression like '1847 * 293'.","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}
]

tool_map = {"get_weather": get_weather, "calculator": calculator}

# CHATBOT LOOP

chat_history = []
print("Chatbot started. Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    chat_history.append({"role": "user", "content": user_input})
    response   = client.chat.completions.create(model="llama-3.3-70b-versatile", messages=chat_history, tools=tools)
    ai_message = response.choices[0].message

    if response.choices[0].finish_reason == "tool_calls":
        chat_history.append(ai_message)
        tool_name   = ai_message.tool_calls[0].function.name
        tool_args   = json.loads(ai_message.tool_calls[0].function.arguments)
        tool_result = tool_map[tool_name](**tool_args)
        chat_history.append({"role": "tool", "tool_call_id": ai_message.tool_calls[0].id, "content": tool_result})
        bot_reply = client.chat.completions.create(model="llama-3.3-70b-versatile", messages=chat_history, tools=tools).choices[0].message.content
    else:
        bot_reply = ai_message.content

    chat_history.append({"role": "assistant", "content": bot_reply})
    print("Bot:", bot_reply)
```

---

## Line by line what each part does

### Part 1 - Imports and setup

```python
import os, json, requests
from groq import Groq
from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
```

| Line | What it does |
|------|-------------|
| `import os, json, requests` | `os` reads the API key from the environment. `json` converts the AI tool arguments from a string into a dictionary. `requests` makes calls to the weather API |
| `from groq import Groq` | imports the Groq client |
| `from dotenv import load_dotenv` | lets us load the `.env` file |
| `load_dotenv()` | reads the `.env` file so `os.getenv` can find the key |
| `client = Groq(...)` | creates the Groq client using our API key |

`json` is the only new import compared to the last guide. We need it because the AI sends tool arguments as a JSON string and we have to convert it into a real Python dictionary before we can use it.

---

### Part 2 - The two tool functions

```python
def get_weather(city: str) -> str:
    geo     = requests.get(f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1").json()
    lat,lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]
    weather = requests.get(f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true").json()
    return f"Weather in {city}: {weather['current_weather']['temperature']}°C"
```

| Line | What it does |
|------|-------------|
| `def get_weather(city: str) -> str:` | defines a function. `city: str` means the input must be a string. `-> str` means the output is also a string |
| `geo = requests.get(...).json()` | calls the free geocoding API with the city name and converts the response into a Python dictionary |
| `lat,lon = geo["results"][0]["latitude"], geo["results"][0]["longitude"]` | pulls out the latitude and longitude from the first result in the dictionary |
| `weather = requests.get(...).json()` | calls the free weather API using the lat and lon we just got |
| `return f"Weather in {city}: {weather[...]}°C"` | returns a clean readable string like `Weather in Islamabad: 34°C` |

Both APIs used here are completely free and need no API key.

```mermaid
flowchart LR
    A["📥 city = Islamabad"]:::blue -->|geocoding API| B["📍 lat = 33.72\nlon = 73.06"]:::teal
    B -->|weather API| C["🌤️ temp = 34°C"]:::teal
    C --> D["📤 Weather in Islamabad: 34°C"]:::green

    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
```

```python
def calculator(expression: str) -> str:
    return str(eval(expression))
```

| Line | What it does |
|------|-------------|
| `def calculator(expression: str) -> str:` | defines a function that takes a math string and returns a string |
| `eval(expression)` | built in Python function that takes a string like `1847 * 293` and runs it as real Python code and gives back the number `541171` |
| `str(...)` | converts the number to a string because everything we return to the AI must be text |

```mermaid
flowchart LR
    A["📥 1847 * 293"]:::blue -->|eval| B["🧮 Python calculates"]:::teal --> C["📤 541171"]:::green

    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
```

These are completely normal Python functions. The AI does not run them directly. We run them ourselves when the AI asks us to.

---

### Part 3 - The tools list

```python
tools = [
    {"type":"function","function":{"name":"get_weather","description":"Get current weather for a given city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
    {"type":"function","function":{"name":"calculator","description":"Calculate a math expression like '1847 * 293'.","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}
]
```

This list is how we tell the AI what tools exist. We send it to Groq with every message. Each item in the list describes one tool.

| Key | What it does |
|-----|-------------|
| `type: function` | always write this exactly. Tells Groq this item is a function tool |
| `name` | must exactly match the Python function name. `get_weather` matches `def get_weather` |
| `description` | plain English. The AI reads this to decide when to use this tool. Write it clearly |
| `parameters` | tells the AI what input the function needs |
| `properties` | lists each input and its type |
| `required` | tells the AI this input is not optional. It must always be provided |

The `description` is the most important key. The AI reads it and picks the right tool based on what you typed.

```mermaid
flowchart TD
    T["📋 tools list sent to Groq"]:::purple
    T --> T1["Tool 1: get_weather\nGet current weather for a given city"]:::teal
    T --> T2["Tool 2: calculator\nCalculate a math expression"]:::teal
    T1 --> AI["🧠 AI reads both descriptions\nand knows when to use each one"]:::blue
    T2 --> AI

    classDef purple fill:#2d1b4e,stroke:#8b5cf6,color:#c4b5fd
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
```

---

### Part 4 - The tool map

```python
tool_map = {"get_weather": get_weather, "calculator": calculator}
```

This is a simple dictionary. The key is the tool name as a string. The value is the actual Python function.

We need this because when the AI wants a tool it sends us the tool name as a string like `"calculator"`. We cannot call a string directly. We use `tool_map["calculator"]` to get the real function and then call it.

| Key string | Actual function |
|-----------|----------------|
| `"get_weather"` | the `get_weather` function |
| `"calculator"` | the `calculator` function |

---

### Part 5 - The chatbot loop

```python
chat_history = []
print("Chatbot started. Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    chat_history.append({"role": "user", "content": user_input})
    response   = client.chat.completions.create(model="llama-3.3-70b-versatile", messages=chat_history, tools=tools)
    ai_message = response.choices[0].message
```

| Line | What it does |
|------|-------------|
| `chat_history = []` | empty list that will store all messages just like the last guide |
| `while True:` | runs forever until the user types exit |
| `chat_history.append(...)` | saves the user message into history with role user |
| `client.chat.completions.create(...)` | sends the full history and the tools list to Groq |
| `tools=tools` | the only new parameter compared to the last guide. This tells the AI what tools are available |
| `ai_message = response.choices[0].message` | saves the full message object from the AI. We need this in the next step |

---

### Part 6 - Did the AI want a tool?

```python
if response.choices[0].finish_reason == "tool_calls":
    # AI wants a tool
else:
    bot_reply = ai_message.content
```

`finish_reason` tells us why the AI stopped generating text.

| finish_reason | What it means |
|--------------|--------------|
| `"stop"` | AI gave a normal reply. Just read `ai_message.content` and print it |
| `"tool_calls"` | AI wants to call a tool. We need to run it ourselves and send the result back |

```mermaid
flowchart TD
    R["📥 response from Groq"]:::blue --> CHECK{"finish_reason?"}:::teal
    CHECK -->|stop| NORMAL["🗣️ Normal reply\nread ai_message.content"]:::green
    CHECK -->|tool_calls| TOOL["🛠️ AI wants a tool\nwe need to run it"]:::purple

    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
    classDef purple fill:#2d1b4e,stroke:#8b5cf6,color:#c4b5fd
```

---

### Part 7 - Run the tool and get the final reply

```python
chat_history.append(ai_message)
tool_name   = ai_message.tool_calls[0].function.name
tool_args   = json.loads(ai_message.tool_calls[0].function.arguments)
tool_result = tool_map[tool_name](**tool_args)
chat_history.append({"role": "tool", "tool_call_id": ai_message.tool_calls[0].id, "content": tool_result})
bot_reply = client.chat.completions.create(model="llama-3.3-70b-versatile", messages=chat_history, tools=tools).choices[0].message.content
```

| Line | What it does |
|------|-------------|
| `chat_history.append(ai_message)` | saves the AI tool request into history. Groq requires this step. It will throw an error if you skip it |
| `ai_message.tool_calls[0].function.name` | gets the name of the tool the AI wants. For example `"calculator"` |
| `ai_message.tool_calls[0].function.arguments` | gets the arguments as a JSON string. For example `'{"expression": "1847 * 293"}'` |
| `json.loads(...)` | converts that JSON string into a real Python dictionary. For example `{"expression": "1847 * 293"}` |
| `tool_map[tool_name](**tool_args)` | looks up the real function by name and calls it. `**tool_args` unpacks the dictionary as keyword arguments. Same as writing `calculator(expression="1847 * 293")` |
| `tool_result` | the string our Python function returns. For example `"541171"` |
| `"role": "tool"` | saves the result with this special role so Groq knows it is a tool result and not a user message |
| `"tool_call_id": ai_message.tool_calls[0].id` | links this result back to the exact tool call that asked for it |
| `client.chat.completions.create(...)` | calls Groq a second time. Now the AI can see the tool result in history and write a proper reply |

```mermaid
flowchart TD
    A["🤖 AI says call calculator\nwith 1847 * 293"]:::purple
    A -->|save to history| B["📋 ai_message saved\ninto chat_history"]:::purple
    B -->|json.loads| C["📦 tool_args = expression: 1847 * 293"]:::teal
    C -->|tool_map + tool_args| D["🧮 calculator runs\nreturns 541171"]:::teal
    D -->|save with role tool| E["📋 tool result saved\ninto chat_history"]:::purple
    E -->|second API call| F["🌐 Groq reads history\nand tool result"]:::blue
    F --> G["🗣️ Bot: 1847 x 293 = 541171"]:::green

    classDef purple fill:#2d1b4e,stroke:#8b5cf6,color:#c4b5fd
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
```

---

## How tools actually work

This is the most important concept in this whole guide.

The AI cannot run Python code. It can only ask us to run it.

What always happens is two API calls. Never one.

```mermaid
flowchart TD
    C1["📞 First API call"]:::label
    C1 --> C1A["We send messages and tools list"]:::blue
    C1A --> C1B["AI reads your message\nand all tool descriptions"]:::blue
    C1B --> C1C["AI replies: please run calculator\nwith 1847 * 293"]:::purple

    C2["📞 Second API call"]:::label
    C2 --> C2A["We run the Python function ourselves\nand get the result"]:::teal
    C2A --> C2B["We send messages and tool result"]:::blue
    C2B --> C2C["AI reads the result\nand writes a proper reply"]:::green

    classDef label fill:#252535,stroke:#4a4a6a,color:#c0c0d8,font-weight:bold
    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef purple fill:#2d1b4e,stroke:#8b5cf6,color:#c4b5fd
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
```

The AI is like a manager. It reads your message and picks the right tool and tells us to run it. We run it and bring back the result. Then the AI writes the final reply using that result.

---

## How it all flows

```mermaid
flowchart TD
    START["▶️ Code starts"]:::gray
    START --> LOAD["📄 env loaded · Groq ready\ntools and tool_map defined"]:::blue
    LOAD --> HIST["📋 chat_history = empty list"]:::purple
    HIST --> LOOP["🔁 Loop begins"]:::gray
    LOOP --> INPUT["💬 You type something"]:::blue
    INPUT --> EXIT{"typed exit?"}:::teal
    EXIT -->|yes| BYE["👋 Loop stops"]:::red
    EXIT -->|no| APP1["📋 Append your message\nrole: user"]:::purple
    APP1 --> API1["🌐 Send chat_history and tools\nto Groq first call"]:::blue
    API1 --> CHECK{"finish_reason?"}:::teal
    CHECK -->|stop| DIRECT["🗣️ Normal reply\nread ai_message.content"]:::green
    CHECK -->|tool_calls| SAVETC["📋 Save AI tool request\ninto chat_history"]:::purple
    SAVETC --> RUN["🛠️ Get tool name and args\nrun the Python function"]:::teal
    RUN --> SAVERES["📋 Save tool result\ninto history role: tool"]:::purple
    SAVERES --> API2["🌐 Send updated history\nto Groq second call"]:::blue
    API2 --> FINAL["🗣️ AI replies using\nthe tool result"]:::green
    DIRECT --> SAVEBOT["📋 Append bot reply\nrole: assistant"]:::purple
    FINAL --> SAVEBOT
    SAVEBOT --> PRINT["🖨️ Print the reply"]:::green
    PRINT --> LOOP

    classDef gray fill:#252535,stroke:#4a4a6a,color:#c0c0d8
    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
    classDef purple fill:#2d1b4e,stroke:#8b5cf6,color:#c4b5fd
    classDef teal fill:#0f3030,stroke:#2dd4bf,color:#99f6e4
    classDef green fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
    classDef red fill:#3a0f0f,stroke:#ef4444,color:#fca5a5
```

---

## Word List

| Word | Simple meaning |
|------|--------------|
| Tool | a normal Python function the AI can ask us to call |
| `tools` | a list of dictionaries that describes all available functions to the AI |
| `tool_map` | a dictionary that maps a tool name string to the actual Python function |
| `finish_reason` | why the AI stopped. `stop` means normal reply. `tool_calls` means it wants a tool |
| `tool_calls` | the tool request the AI sends back when it wants a function called |
| `tool_call_id` | a unique ID that links the tool result back to the tool call that asked for it |
| `json.loads()` | converts a JSON string into a Python dictionary |
| `**tool_args` | unpacks a dictionary into keyword arguments. Same as writing them out one by one |
| `eval()` | runs a math string as actual Python code and returns the number result |
| `-> str` | means this function will always return a string |
| `city: str` | means this input must be a string |

---

## What's Next?

```mermaid
flowchart TD
    A["✅ You finished this guide\nyour chatbot can now use real tools!"]:::done
    A --> B["🤖 Next - Build an Agent\ngive your AI the power to plan\nand act in multiple steps automatically"]:::blue

    classDef done fill:#1a3a2a,stroke:#34d399,color:#6ee7b7
    classDef blue fill:#1e3a5f,stroke:#4a8fd4,color:#a8d4ff
```

---

*Made by Abdul Samad*

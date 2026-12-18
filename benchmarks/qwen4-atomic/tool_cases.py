"""30 single-call tool prompts with the expected function and arguments.

Expected argument values:
  - a string: must match after trimming and case-folding,
  - a number: must be numerically equal (strings like "25" are accepted),
  - None: the argument must be present, any value (free text like an email body).
Arguments not listed are not checked.
"""

from __future__ import annotations


def _fn(name, description, props, required):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
N = {"type": "number"}
I = {"type": "integer"}

TOOLS = [
    _fn("get_weather", "Current weather for a city.",
        {"city": S, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"]),
    _fn("convert_currency", "Convert an amount between two ISO-4217 currencies.",
        {"amount": N, "from_currency": S, "to_currency": S},
        ["amount", "from_currency", "to_currency"]),
    _fn("set_timer", "Start a countdown timer.", {"minutes": I, "label": S}, ["minutes"]),
    _fn("get_stock_price", "Latest price for a stock ticker symbol.", {"ticker": S}, ["ticker"]),
    _fn("search_flights", "Search flights. Airports are IATA codes, date is YYYY-MM-DD.",
        {"origin": S, "destination": S, "date": S, "passengers": I},
        ["origin", "destination", "date"]),
    _fn("send_email", "Send an email.", {"to": S, "subject": S, "body": S},
        ["to", "subject", "body"]),
    _fn("create_event", "Create a calendar event. date is YYYY-MM-DD, time is HH:MM (24h).",
        {"title": S, "date": S, "time": S, "duration_minutes": I}, ["title", "date", "time"]),
    _fn("translate", "Translate text to a target language (ISO-639-1 code).",
        {"text": S, "target_language": S}, ["text", "target_language"]),
]

CASES = [
    ("What's the weather like in Lisbon right now?", "get_weather", {"city": "Lisbon"}),
    ("Is it cold in Oslo today? Give me the temperature in celsius.", "get_weather",
     {"city": "Oslo", "unit": "celsius"}),
    ("Tell me the current weather in Chicago, in fahrenheit please.", "get_weather",
     {"city": "Chicago", "unit": "fahrenheit"}),
    ("Do I need an umbrella in Tokyo today?", "get_weather", {"city": "Tokyo"}),
    ("How much is 250 US dollars in euros?", "convert_currency",
     {"amount": 250, "from_currency": "USD", "to_currency": "EUR"}),
    ("Convert 1000 Japanese yen to British pounds.", "convert_currency",
     {"amount": 1000, "from_currency": "JPY", "to_currency": "GBP"}),
    ("I have 75.5 Swiss francs, how many Brazilian reais is that?", "convert_currency",
     {"amount": 75.5, "from_currency": "CHF", "to_currency": "BRL"}),
    ("Set a timer for 25 minutes.", "set_timer", {"minutes": 25}),
    ("Start a 10 minute timer called tea.", "set_timer", {"minutes": 10, "label": "tea"}),
    ("Remind me in an hour and a half with a timer.", "set_timer", {"minutes": 90}),
    ("What's Apple's stock trading at?", "get_stock_price", {"ticker": "AAPL"}),
    ("Give me the latest NVDA price.", "get_stock_price", {"ticker": "NVDA"}),
    ("How is Microsoft stock doing right now?", "get_stock_price", {"ticker": "MSFT"}),
    ("Find flights from JFK to LHR on 2027-03-14.", "search_flights",
     {"origin": "JFK", "destination": "LHR", "date": "2027-03-14"}),
    ("Search for flights from San Francisco (SFO) to Tokyo Haneda (HND) on 2027-01-05 "
     "for 2 passengers.", "search_flights",
     {"origin": "SFO", "destination": "HND", "date": "2027-01-05", "passengers": 2}),
    ("I need to fly from GRU to LIS on 2027-02-20.", "search_flights",
     {"origin": "GRU", "destination": "LIS", "date": "2027-02-20"}),
    ("Book-search: CDG to FCO, 2027-06-01, 3 people.", "search_flights",
     {"origin": "CDG", "destination": "FCO", "date": "2027-06-01", "passengers": 3}),
    ("Email alice@example.com with subject 'Lunch' and tell her I'm running 10 minutes late.",
     "send_email", {"to": "alice@example.com", "subject": "Lunch", "body": None}),
    ("Send bob@example.org an email titled 'Report ready' saying the Q3 report is uploaded.",
     "send_email", {"to": "bob@example.org", "subject": "Report ready", "body": None}),
    ("Write to team@example.net, subject 'Standup moved', body: standup is at 10:30 tomorrow.",
     "send_email", {"to": "team@example.net", "subject": "Standup moved", "body": None}),
    ("Create an event 'Dentist' on 2027-01-12 at 15:30.", "create_event",
     {"title": "Dentist", "date": "2027-01-12", "time": "15:30"}),
    ("Put 'Project kickoff' in my calendar for 2027-02-01 at 09:00, lasting 60 minutes.",
     "create_event", {"title": "Project kickoff", "date": "2027-02-01", "time": "09:00",
                      "duration_minutes": 60}),
    ("Schedule 'Gym' on 2027-01-08 at 18:00 for 45 minutes.", "create_event",
     {"title": "Gym", "date": "2027-01-08", "time": "18:00", "duration_minutes": 45}),
    ("Add a calendar event called 'Call mom' on 2027-03-03 at 20:15.", "create_event",
     {"title": "Call mom", "date": "2027-03-03", "time": "20:15"}),
    ("Translate 'good morning, how are you?' to Portuguese.", "translate",
     {"text": None, "target_language": "pt"}),
    ("How do you say 'where is the train station' in German?", "translate",
     {"text": None, "target_language": "de"}),
    ("Translate 'thank you very much' into Japanese.", "translate",
     {"text": None, "target_language": "ja"}),
    ("Please translate 'the meeting is cancelled' to French.", "translate",
     {"text": None, "target_language": "fr"}),
    ("What's the weather in Buenos Aires? Use celsius.", "get_weather",
     {"city": "Buenos Aires", "unit": "celsius"}),
    ("Convert 42 euros to US dollars.", "convert_currency",
     {"amount": 42, "from_currency": "EUR", "to_currency": "USD"}),
]

assert len(CASES) == 30, len(CASES)

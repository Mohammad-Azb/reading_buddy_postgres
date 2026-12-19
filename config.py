"""
CONCEPT: nothing LangGraph-specific here — just wiring up a free LLM.

Gemini via Google AI Studio (https://aistudio.google.com/apikey)
has a free tier (no credit card) and is fast/cheap, which is pleasant for a
learning project where you'll be re-running the graph a lot. Swap this out
for any other langchain chat model (ChatOpenAI, ChatGroq, ChatOllama...) if
you prefer — everything else in this project is provider-agnostic, since it
only relies on `.bind_tools()` / `.invoke()` working the standard way.
"""
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise RuntimeError(
        "GOOGLE_API_KEY is not set.\n"
        "1) Get a free key at https://aistudio.google.com/apikey\n"
        "2) Copy .env.example to .env and paste it in."
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite", # gemini-3.5-flash-lite or  gemini-3.6-flash
    # gemini-3.6-flash ignores `temperature` (it uses fixed sampling defaults),
    # so it is not set here.
    max_retries=2,  # the default (6) can hide a quota problem behind minutes of waiting
    timeout=90,     # seconds per request
)
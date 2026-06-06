"""
llm.py
──────
Single factory function so every agent gets the same LLM instance.
Switch provider via LLM_PROVIDER in .env.

Supported Providers:
  - 'openai'    ➔ (Requires OPENAI_API_KEY)
  - 'anthropic' ➔ (Requires ANTHROPIC_API_KEY)
  - 'groq'      ➔ (Requires GROQ_API_KEY) — Free Tier Llama-3 models
  - 'gemini'    ➔ (Requires GEMINI_API_KEY) — Free Tier Gemini-1.5 models
"""

import os
from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel

load_dotenv()


def get_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model    = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(model=model, temperature=0)

    if provider == "groq":
        # Fast hosted inference. Recommended production model: 'llama-3.3-70b-versatile'
        from langchain_groq import ChatGroq
        return ChatGroq(model=model, temperature=0)

    if provider == "gemini":
        # Free-tier alternative from Google AI Studio. Recommended model: 'gemini-1.5-flash'
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=0)

    raise ValueError(
        f"Unsupported LLM_PROVIDER: {provider!r}. "
        f"Use 'openai', 'anthropic', 'groq', or 'gemini'."
    )

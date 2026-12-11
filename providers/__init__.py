"""Provider registry. Tests may replace entries in PROVIDER_CLASSES with fakes."""
from providers.gemini_provider import GeminiProvider
from providers.groq_provider import GroqProvider
from providers.openai_provider import OpenAIProvider

PROVIDER_CLASSES = {"openai": OpenAIProvider, "gemini": GeminiProvider, "groq": GroqProvider}

import google.generativeai as genai
from app.core.config import get_settings

settings = get_settings()
genai.configure(api_key=settings.GEMINI_API_KEY)

try:
    models = genai.list_models()
    for m in models:
        print(f"Model: {m.name}")
        if 'generateContent' in m.supported_generation_methods:
            print("  - supports generateContent")
except Exception as e:
    print(f"Error listing models: {e}")

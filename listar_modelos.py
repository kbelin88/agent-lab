"""Lista os modelos que as tuas chaves conseguem usar (Gemini e NVIDIA NIM).
Nao imprime as chaves. Uso: uv run python listar_modelos.py
"""
import os

from dotenv import load_dotenv

load_dotenv()

print("== Gemini ==")
chave_gemini = os.getenv("GEMINI_API_KEY")
if not chave_gemini:
    print("(GEMINI_API_KEY vazia no .env)")
else:
    from google import genai

    cliente = genai.Client(api_key=chave_gemini)
    for m in cliente.models.list():
        # so os que geram texto (os outros sao de embeddings, imagem, etc.)
        if "generateContent" in (m.supported_actions or []):
            print(" ", m.name.removeprefix("models/"))

print()
print("== NVIDIA NIM ==")
chave_nvidia = os.getenv("NVIDIA_API_KEY")
if not chave_nvidia:
    print("(NVIDIA_API_KEY vazia no .env)")
else:
    from openai import OpenAI

    cliente = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1", api_key=chave_nvidia
    )
    for m in sorted(cliente.models.list(), key=lambda m: m.id):
        print(" ", m.id)

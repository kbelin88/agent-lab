"""A porta unica do laboratorio.

Toda chamada a um modelo, em todas as condicoes, passa por chamar().
Por fora: entra quem chama + mensagens; sai texto + tokens.
Por dentro: o provedor (Gemini ou NIM) fica escondido.
"""
import os
import sys
import time


from dotenv import load_dotenv

load_dotenv()

_clientes = {}  # cada cliente e criado uma vez so, na primeira chamada


# ---------- tradutor 1: Gemini ----------
def _gemini(mensagens):
    from google import genai
    from google.genai import types

    if "gemini" not in _clientes:
        _clientes["gemini"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    cliente = _clientes["gemini"]
    modelo = os.environ["GEMINI_MODELO"]

    # o Gemini quer o "sistema" separado da conversa
    sistema = "\n".join(m["texto"] for m in mensagens if m["papel"] == "sistema")
    conversa = [
        types.Content(
            role="user" if m["papel"] == "usuario" else "model",
            parts=[types.Part(text=m["texto"])],
        )
        for m in mensagens
        if m["papel"] != "sistema"
    ]
    resp = cliente.models.generate_content(
        model=modelo,
        contents=conversa,
        config=types.GenerateContentConfig(system_instruction=sistema or None),
    )
    uso = resp.usage_metadata
    return {
        "modelo": modelo,
        "texto": resp.text or "",
        "tokens_entrada": uso.prompt_token_count or 0,
        "tokens_saida": uso.candidates_token_count or 0,
        "tokens_pensamento": uso.thoughts_token_count or 0,
    }


# ---------- tradutor 2: NVIDIA NIM (formato OpenAI) ----------
def _nim(mensagens):
    from openai import OpenAI

    if "nim" not in _clientes:
        _clientes["nim"] = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.environ["NVIDIA_API_KEY"],
        )
    cliente = _clientes["nim"]
    modelo = os.environ["NIM_MODELO"]

    papeis = {"sistema": "system", "usuario": "user", "modelo": "assistant"}
    resp = cliente.chat.completions.create(
        model=modelo,
        messages=[{"role": papeis[m["papel"]], "content": m["texto"]} for m in mensagens],
    )
    return {
        "modelo": modelo,
        "texto": resp.choices[0].message.content or "",
        "tokens_entrada": resp.usage.prompt_tokens,
        "tokens_saida": resp.usage.completion_tokens,
        "tokens_pensamento": None,  # desconhecido: o NIM mistura pensamento na saida
    }


_PROVEDORES = {"gemini": _gemini, "nim": _nim}


# ---------- a porta ----------
def chamar(quem, mensagens, provedor="gemini"):
    """quem: nome de quem chama (ex.: "pesquisador").
    mensagens: lista de {"papel": "sistema"|"usuario"|"modelo", "texto": "..."}.
    """
    inicio = time.time()
    resultado = _PROVEDORES[provedor](mensagens)
    resultado["quem"] = quem
    resultado["provedor"] = provedor
    resultado["segundos"] = round(time.time() - inicio, 2)
    return resultado


# ---------- teste rapido ----------
if __name__ == "__main__":
    pergunta = [
        {"papel": "sistema", "texto": "Responde em uma frase curta, em portugues."},
        {"papel": "usuario", "texto": "Em que ano foi inaugurada a Ponte 25 de Abril, em Lisboa?"},
    ]
    for provedor in sys.argv[1:] or ["gemini", "nim"]:
        r = chamar("teste", pergunta, provedor)
        print(f"== {r['provedor']} ({r['modelo']}) - {r['segundos']} s ==")
        print("  texto:", r["texto"].strip())
        print(f"  tokens: entrada {r['tokens_entrada']}, saida {r['tokens_saida']}, "
              f"pensamento {r['tokens_pensamento']}")
        print()
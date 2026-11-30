"""Carga única del LLM local y caché de respuestas en disco.

- generar(mensajes, max_tokens) → texto de la respuesta (decodificación voraz, do_sample=False)
- duracion(mensajes, max_tokens) → segundos que tardó el modelo en generar esa respuesta (guardados en la caché)

El modelo (Qwen2.5-1.5B-Instruct) se carga la primera vez que se pide una respuesta que no está en la caché.
La caché es un dict JSON «petición → {respuesta, segundos}» en cache_llm/respuestas.json: volver a ejecutar un notebook
no vuelve a llamar al modelo, y las respuestas guardadas no cambian entre ejecuciones (reproducibilidad).
La usan A8 (intención), B4 (extracción), C6 (re-ranking) y los experimentos E3/E4.
"""
import json, os, threading

MODELO = "Qwen/Qwen2.5-1.5B-Instruct"
RUTA_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_llm", "respuestas.json")

_modelo = _tokenizador = _dispositivo = None
_cache = None
_cerrojo = threading.Lock()


def _cargar_cache():
    global _cache
    if _cache is None:
        _cache = {}
        if os.path.exists(RUTA_CACHE):
            with open(RUTA_CACHE, encoding="utf-8") as f:
                _cache = json.load(f)
    return _cache


def _guardar_cache():
    os.makedirs(os.path.dirname(RUTA_CACHE), exist_ok=True)
    tmp = RUTA_CACHE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_cache, f, ensure_ascii=False)
    os.replace(tmp, RUTA_CACHE)          # escritura atómica: una interrupción no corrompe la caché


def cargar_modelo():
    """Carga el modelo y el tokenizador una sola vez (MPS en Mac con Apple Silicon, CUDA si hay, si no CPU)."""
    global _modelo, _tokenizador, _dispositivo
    if _modelo is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.manual_seed(0)
        if torch.cuda.is_available():
            _dispositivo, tipo = "cuda", torch.float16
        elif torch.backends.mps.is_available():
            _dispositivo, tipo = "mps", torch.float16
        else:
            _dispositivo, tipo = "cpu", torch.float32
        _tokenizador = AutoTokenizer.from_pretrained(MODELO)
        _modelo = AutoModelForCausalLM.from_pretrained(MODELO, dtype=tipo).to(_dispositivo).eval()
    return _modelo, _tokenizador


def _clave(mensajes, max_tokens):
    return json.dumps({"modelo": MODELO, "max_tokens": max_tokens, "mensajes": mensajes}, ensure_ascii=False, sort_keys=True)


def en_cache(mensajes, max_tokens=32):
    return _clave(mensajes, max_tokens) in _cargar_cache()


def duracion(mensajes, max_tokens=32):
    """Segundos de generación medidos la primera vez (con la caché, repetir la llamada no cuesta nada:
    para la columna «ms por frase» se usa este tiempo real). None si la respuesta no está en la caché."""
    e = _cargar_cache().get(_clave(mensajes, max_tokens))
    return e["segundos"] if e else None


def generar(mensajes, max_tokens=32):
    """mensajes: lista de {"role": "system"|"user"|"assistant", "content": str} (formato de chat).
    Devuelve la respuesta del modelo (sin el prompt), con decodificación voraz: misma entrada → misma salida."""
    clave = _clave(mensajes, max_tokens)
    cache = _cargar_cache()
    if clave in cache:
        return cache[clave]["respuesta"]
    import time, torch
    with _cerrojo:
        modelo, tok = cargar_modelo()
        t0 = time.perf_counter()
        entrada = tok.apply_chat_template(mensajes, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        entrada = {k: v.to(_dispositivo) for k, v in entrada.items()}
        with torch.no_grad():
            salida = modelo.generate(**entrada, max_new_tokens=max_tokens, do_sample=False, temperature=None,
                                     top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
        respuesta = tok.decode(salida[0, entrada["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if _dispositivo == "mps":
            torch.mps.synchronize()
        cache[clave] = {"respuesta": respuesta, "segundos": time.perf_counter() - t0}
        _guardar_cache()
    return respuesta

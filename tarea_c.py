"""Tarea C · Entrada de la agenda referida. Enfoques del notebook 2C reutilizables desde los notebooks 3 y 4.

Cada entrada de la agenda es un documento (documento) y la frase es la consulta (consulta). Cada enfoque es
ranking(texto, agenda) → ids de la agenda, TODOS, de más a menos parecido:
- ranking_claves  → C1 (raíces en común)        - ranking_bm25 / ranking_tfidf → C2
- ranking_estatico → C3 (vectores de spaCy)     - ranking_frases → C4 (MiniLM)
- ranking_hibrido → C5 (fusión RRF de C2 y C4)  - ranking_llm → C6 (un LLM reordena los 5 primeros)
- puntuaciones_hibrido(texto, agenda) → {id: puntuación} (el asistente la usa para detectar ambigüedad)
- ranking_agenda(texto, agenda) → enfoque elegido (lo usan el asistente y generar_predicciones)

Los campos del documento, la limpieza de la consulta, los pesos y el prompt se han elegido mirando solo mi_train.jsonl.
"""
import datetime as dt, re
import numpy as np

from utilidades import normalizar, sin_tildes, stopwords, tokenizar

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def fecha_en_texto(a):
    """«jueves 12 de febrero 10:00» (cadena vacía si la entrada no tiene fecha)."""
    if not a.get("fecha"):
        return ""
    d = dt.date.fromisoformat(a["fecha"])
    return f"{DIAS[d.weekday()]} {d.day} de {MESES[d.month - 1]}" + (f" {a['hora']}" if a.get("hora") else "")


# Configuraciones de campos que se comparan en el notebook 2C (sobre mi_train)
CAMPOS = {
    "titulo": ["titulo"],
    "titulo+contexto": ["titulo", "lugar", "personas", "asignatura"],
    "titulo+contexto+fecha": ["titulo", "lugar", "personas", "asignatura", "fecha"],
}


def documento(a, campos="titulo+contexto"):
    """Texto que representa una entrada de la agenda."""
    v = {"titulo": a["titulo"], "lugar": a.get("lugar"), "personas": " ".join(a.get("personas") or []),
         "asignatura": a.get("asignatura"), "fecha": fecha_en_texto(a)}
    partes = []
    for c in CAMPOS[campos]:
        # no repetir lo que ya dice el título («Tutoría con Javier» + personas: Javier), que falsearía los conteos
        if v[c] and sin_tildes(v[c].lower()) not in sin_tildes(" ".join(partes).lower()):
            partes.append(v[c])
    return ". ".join(partes)


# Palabras de la ACCIÓN, no del contenido («quita», «ya he», «cuándo era»): sobran para buscar en la agenda.
R_ACCION = re.compile(
    r"^(?:borr\w*|elimin\w*|quit\w*|cancel\w*|anul\w*|olvida\w*|cambi\w*|muev\w*|mov\w*|pas[ae]\w*|pasad\w*|retras\w*|adelant\w*|aplaz\w*"
    r"|tach\w*|marc\w*|complet\w*|hech[oa]s?|termin\w*|acab\w*|list[oa]s?|suspend\w*|tarea|cita|apunt\w*|pon|dej\w*"
    r"|cuando|donde|que|hora|dia|para|hasta|tenia|tengo|tenido|era|fue|es|ya|no|lo|acuerdo|favor|por|ahora|mejor|empieza|final|todavia"
    r"|mismo|misma|tarde|antes|hace|falta|al|he|ha|han|esta|estan|va|voy|ir|cosa|cosas|menos|mas|solo|quedado|quedaba)$")
# Expresiones de fecha y hora: en «modificar» son el valor NUEVO, así que no describen la entrada
R_TEMPORAL = re.compile(r"^(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo|hoy|manana|mañana|pasado|semana|viene|proxim[oa]|fin|mes|noche"
                        r"|mediodia|media|cuarto|enero|febrero|marzo|dentro|dias?|semanas?|\d+|\d+[:.]\d+)$")


def consulta(texto, limpiar=True):
    """Texto de la consulta: normalizado (minúsculas, abreviaturas, números) y, si limpiar, sin las palabras de acción ni
    de tiempo. Si al limpiar no queda nada, se devuelve sin limpiar."""
    t = normalizar(texto, abreviaturas=True, numeros=True)
    if not limpiar:
        return t
    toks = [w for w in tokenizar(t) if re.match(r"\w", w)]
    quedan = [w for w in toks if not R_ACCION.match(sin_tildes(w)) and not R_TEMPORAL.match(sin_tildes(w))]
    return " ".join(quedan) if _hay_contenido(quedan) else t


def _hay_contenido(palabras):
    sw = stopwords()
    return any(w not in sw and len(w) > 1 for w in palabras)


def solo_temporal(texto):
    """True si la frase no describe la entrada con palabras («borra lo que tengo el jueves a las 10»)."""
    toks = [w for w in tokenizar(normalizar(texto, abreviaturas=True, numeros=True)) if re.match(r"\w", w)]
    return not _hay_contenido([w for w in toks if not R_ACCION.match(sin_tildes(w)) and not R_TEMPORAL.match(sin_tildes(w))])


def puntos_temporales(texto, agenda):
    """Coincidencias de fecha y hora exactas entre la frase (reglas de B1) y cada entrada: 0, 1 o 2."""
    from tarea_b import extraer_reglas
    v = {(e["tipo"], e.get("valor")) for e in extraer_reglas(texto)}
    return np.array([(("FECHA", a.get("fecha")) in v) + (bool(a.get("hora")) and ("HORA", a["hora"]) in v) for a in agenda], dtype=float)


def raices(t):
    """Raíces (Snowball) de las palabras de contenido, sin tildes ni stopwords."""
    r = normalizar(t, quitar_tildes=True, abreviaturas=True, numeros=True, quitar_stopwords=True, raiz="stem")
    return [w for w in r.split() if re.match(r"\w", w) and (len(w) > 1 or w.isdigit())]


def _ordenar(puntos, agenda):
    """ids de mayor a menor puntuación; los empates conservan el orden de la agenda (resultado determinista)."""
    return [agenda[i]["id"] for i in np.argsort(-np.asarray(puntos, dtype=float), kind="stable")]


# --- C1 · Palabras clave con stemming ---------------------------------------------------------------------------
def puntos_claves(texto, agenda, campos="titulo+contexto", limpiar=True):
    q = set(raices(consulta(texto, limpiar)))
    return [len(q & set(raices(documento(a, campos)))) for a in agenda]


def ranking_claves(texto, agenda, **kw):
    return _ordenar(puntos_claves(texto, agenda, **kw), agenda)


# --- C2 · BM25 y TF-IDF -----------------------------------------------------------------------------------------
def puntos_bm25(texto, agenda, campos="titulo+contexto", limpiar=True, k1=1.2, b=0.5):
    from rank_bm25 import BM25Plus      # BM25Plus: el IDF es siempre positivo (con 30 documentos BM25Okapi puede dar negativos)
    if not agenda:
        return np.zeros(0)
    q = raices(consulta(texto, limpiar))
    docs = [raices(documento(a, campos)) for a in agenda]
    s = np.array(BM25Plus(docs, k1=k1, b=b, delta=0.5).get_scores(q)) if q else np.zeros(len(agenda))
    comunes = np.array([bool(set(q) & set(d)) for d in docs])
    return np.where(comunes, s, 0.0)    # sin ninguna raíz en común, 0 (BM25Plus suma delta a todos)


def ranking_bm25(texto, agenda, **kw):
    return _ordenar(puntos_bm25(texto, agenda, **kw), agenda)


def puntos_tfidf(texto, agenda, campos="titulo+contexto", limpiar=True):
    """Coseno TF-IDF de raíces + n-gramas de caracteres (estos aguantan faltas de ortografía)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import FeatureUnion
    if not agenda:
        return np.zeros(0)
    docs = [" ".join(raices(documento(a, campos))) for a in agenda]
    v = FeatureUnion([("raices", TfidfVectorizer(lowercase=False, token_pattern=r"(?u)\b\w+\b")),
                      ("chars", TfidfVectorizer(lowercase=False, analyzer="char_wb", ngram_range=(3, 4)))])
    D = v.fit_transform(docs)
    q = v.transform([" ".join(raices(consulta(texto, limpiar)))])
    n = np.sqrt(q.multiply(q).sum()) or 1.0
    return np.asarray((D @ q.T).todense()).ravel() / (n * np.sqrt(2))


def ranking_tfidf(texto, agenda, **kw):
    return _ordenar(puntos_tfidf(texto, agenda, **kw), agenda)


# --- C3 · Embeddings estáticos (media de vectores de spaCy) -----------------------------------------------------
def _vector_estatico(t):
    from utilidades import _nlp
    nlp, sw = _nlp(), stopwords()
    vs = [nlp.vocab[w].vector for w in tokenizar(normalizar(t, abreviaturas=True, numeros=True))
          if w not in sw and re.match(r"\w", w) and nlp.vocab[w].has_vector]
    return np.mean(vs, axis=0) if vs else np.zeros(nlp.vocab.vectors_length)


def _coseno(q, D):
    return D @ q / (np.linalg.norm(D, axis=1) * (np.linalg.norm(q) or 1.0) + 1e-9)


_estaticos = {}


def puntos_estatico(texto, agenda, campos="titulo", limpiar=True):
    if not agenda:
        return np.zeros(0)
    docs = [documento(a, campos) for a in agenda]
    for d in docs:
        if d not in _estaticos:
            _estaticos[d] = _vector_estatico(d)
    return _coseno(_vector_estatico(consulta(texto, limpiar)), np.stack([_estaticos[d] for d in docs]))


def ranking_estatico(texto, agenda, **kw):
    return _ordenar(puntos_estatico(texto, agenda, **kw), agenda)


# --- C4 · Embeddings de frase (MiniLM, el mismo modelo que A6) --------------------------------------------------
def puntos_frases(texto, agenda, campos="titulo", limpiar=False):
    from tarea_a import codificar       # con caché por texto: cada documento se codifica una sola vez
    return _coseno(codificar([consulta(texto, limpiar)])[0], codificar([documento(a, campos) for a in agenda]))


def ranking_frases(texto, agenda, **kw):
    return _ordenar(puntos_frases(texto, agenda, **kw), agenda)


# --- C5 · Híbrido -----------------------------------------------------------------------------------------------
def _rrf(puntos, k):
    """Reciprocal Rank Fusion: 1 / (k + posición). Los empates comparten posición y los documentos con puntuación 0
    (sin coincidencia léxica) no suman: si no, el orden arbitrario de los empates contaría como evidencia."""
    p = np.asarray(puntos, dtype=float)
    pos = np.array([1 + (p > x).sum() for x in p])
    return np.where(p > 0, 1.0 / (k + pos), 0.0)


HIBRIDO = dict(modo="lineal", peso=0.5, k=10)


def puntos_hibrido(texto, agenda, modo=None, peso=None, k=None, lexico=None, semantico=None, temporal=True):
    """modo «rrf» (fusión de posiciones) o «lineal» (suma ponderada de puntuaciones). peso: el de la parte semántica.
    Si la frase solo da la fecha o la hora («borra lo que tengo el jueves a las 10»), manda la coincidencia temporal."""
    if not agenda:
        return np.zeros(0)
    modo, peso, k = modo or HIBRIDO["modo"], HIBRIDO["peso"] if peso is None else peso, k or HIBRIDO["k"]
    lex = np.asarray((lexico or puntos_bm25)(texto, agenda), dtype=float)
    sem = np.asarray((semantico or puntos_frases)(texto, agenda), dtype=float)
    if temporal and solo_temporal(texto):
        return puntos_temporales(texto, agenda) + 0.1 * np.clip(sem, 0, 1)
    if modo == "rrf":
        return (1 - peso) * _rrf(lex, k) + peso * _rrf(sem, k)
    lex = lex / lex.max() if lex.max() > 0 else lex
    return (1 - peso) * lex + peso * np.clip(sem, 0, 1)


def ranking_hibrido(texto, agenda, **kw):
    return _ordenar(puntos_hibrido(texto, agenda, **kw), agenda)


def puntuaciones_hibrido(texto, agenda):
    return dict(zip([a["id"] for a in agenda], map(float, puntos_hibrido(texto, agenda))))


# --- C6 · Re-ranking con LLM ------------------------------------------------------------------------------------
SISTEMA_RERANKING = (
    "Eres un asistente de agenda. El usuario se refiere a UNA entrada de su agenda (para buscarla, cambiarla, completarla o borrarla). "
    "Te doy una lista numerada de candidatas. Elige la entrada a la que se refiere el mensaje, aunque use otras palabras o abreviaturas. "
    "Responde SOLO con el número de la candidata."
)


def mensajes_reranking(texto, candidatas, ejemplos=None):
    def turno(t, cs):
        lista = "\n".join(f"{i}. [{a['tipo']}] {documento(a, 'titulo+contexto+fecha')}" for i, a in enumerate(cs, 1))
        return f"Candidatas:\n{lista}\n\nMensaje: {t}"
    m = [{"role": "system", "content": SISTEMA_RERANKING}]
    for t, cs, n in ejemplos or []:
        m += [{"role": "user", "content": turno(t, cs)}, {"role": "assistant", "content": str(n)}]
    return m + [{"role": "user", "content": turno(texto, candidatas)}]


def ranking_llm(texto, agenda, base=ranking_hibrido, n=5, ejemplos=None):
    """C6. Devuelve (ranking, válida, respuesta): el LLM elige entre los n primeros de `base`; el elegido pasa al primer
    puesto y el resto conserva su orden. Si la respuesta no es el número de una candidata, se queda el ranking de `base`."""
    from llm import generar
    ids = base(texto, agenda)
    if not ids:
        return ids, False, ""
    por_id = {a["id"]: a for a in agenda}
    r = generar(mensajes_reranking(texto, [por_id[i] for i in ids[:n]], ejemplos), max_tokens=6)
    m = re.search(r"\d+", r)
    if not m or not 1 <= int(m.group(0)) <= len(ids[:n]):
        return ids, False, r
    k = int(m.group(0)) - 1
    return [ids[k]] + ids[:k] + ids[k + 1:], True, r


def ejemplos_reranking(corpus, agenda, k, base=ranking_hibrido, n=5, semilla=0):
    """k ejemplos few-shot de `corpus` (siempre mi_train) cuya entrada está entre las n primeras de `base`. Se prefieren
    los que NO están en el primer puesto: si la respuesta fuera siempre «1», el LLM aprendería a no reordenar nada."""
    import random
    por_id = {a["id"]: a for a in agenda}
    cands = []
    for x in corpus:
        if x["ref"]:
            ids = base(x["texto"], agenda)[:n]
            if x["ref"] in ids:
                cands.append((x["texto"], [por_id[i] for i in ids], ids.index(x["ref"]) + 1))
    random.Random(semilla).shuffle(cands)
    cands.sort(key=lambda c: c[2] == 1)                      # estable: primero los que hay que reordenar
    otros = [c for c in cands if c[2] > 1][:(k + 1) // 2]
    primeros = [c for c in cands if c[2] == 1][:k - len(otros)]
    out = []
    while otros or primeros:                                 # intercalados
        out += [otros.pop(0)] if otros else []
        out += [primeros.pop(0)] if primeros else []
    return out


# ---------------------------------------------------------------------------
# Enfoque elegido (fase 4): C5 híbrido
# ---------------------------------------------------------------------------
def ranking_agenda(texto, agenda):
    return ranking_hibrido(texto, agenda)

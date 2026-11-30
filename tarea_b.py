"""Tarea B · Extracción de entidades. Enfoques del notebook 2B reutilizables desde los notebooks 3 y 4.

- extraer_reglas(texto)                     → B1 (expresiones regulares + listas)
- extraer_spacy(texto, completar=False)     → B2 (PERSONA y LUGAR con el NER de spaCy, el resto con B1)
- ModeloBIO(clasificador, capas)            → B3 (embeddings de BETO sin ajustar + MLP o Random Forest, etiquetas BIO)
- extraer_llm(texto, ejemplos)              → B4 (LLM con salida JSON)
- filtrar_otro(entidades, intencion)        → quita las entidades de las frases «otro» (convención del enunciado)
- extraer_entidades(texto)                  → enfoque elegido (lo usan el asistente y generar_predicciones)

Cada enfoque devuelve [{"tipo", "texto", "inicio", "fin", "valor"}] (valor solo en FECHA, HORA, ASIGNATURA y PRIORIDAD).
La normalización del valor está en normalizacion.py. Reglas, listas, hiperparámetros, prompt y ejemplos se han
decidido mirando solo mi_train.jsonl (nunca la validación).
"""
import datetime as dt, json, os, re
import numpy as np

from utilidades import HOY, TIPOS, cargar, nfc
from normalizacion import (ALIAS_DIAS, ASIGNATURAS, DIAS, R_ALTA, R_BAJA, RE_DIA_SEM, RE_MANANA, RE_MES, RE_NUM_LETRAS,
                           norm_fecha, normalizar_entidad, plano)

SEMILLA = 0
AQUI = os.path.dirname(os.path.abspath(__file__))
CON_VALOR = {"FECHA", "HORA", "ASIGNATURA", "PRIORIDAD"}


def _entidad(texto, tipo, i, j):
    e = {"tipo": tipo, "texto": texto[i:j], "inicio": i, "fin": j}
    if tipo in CON_VALOR:
        e["valor"] = normalizar_entidad(tipo, texto[i:j], texto)
    return e


# ---------------------------------------------------------------------------
# B1 · Reglas. Todos los patrones se buscan en plano(texto): minúsculas y sin tildes, con las mismas posiciones.
# ---------------------------------------------------------------------------
_N = rf"(?:\d{{1,2}}|{RE_NUM_LETRAS})"
_QV = r"(?:que|q|k|ke) viene"                              # en mensajería: «q viene», «d» por «de», «x» por «por»
_SEM_VIENE = rf"(?:(?:de? )?la (?:semana|sem) (?:{_QV}|proxima|siguiente)|(?:de? )?la (?:proxima|siguiente) semana)"
_VIENE = rf"(?:{_QV}|proximo|siguiente)"

# «el lunes 2 reuniones», «de las dos reuniones»: el número es una cantidad si lo sigue un nombre en plural
_CANTIDAD = r"(?! (?!(?:antes|despues|menos|los|las|mis|nos|es|tras|lunes|martes|miercoles|jueves|viernes)\b)\w+(?<!mo)s\b)"
_N_DIA = rf"(?:\d{{1,2}}|{'|'.join(n for n in RE_NUM_LETRAS.split('|') if n not in ('un', 'una'))})"
# «martes 17». No si es una hora («lunes 10:30», «jueves 17h», «viernes 9 de la noche») ni una cantidad
R_DIA_NUMERO = re.compile(rf"\b(?:(?:el|del|este) )?(?:{RE_DIA_SEM}),? (?:dia )?{_N_DIA}(?: de (?:{RE_MES}))?\b"
                          rf"(?![:.]\d| ?h\b| de la (?:tarde|noche|madrugada|{RE_MANANA})){_CANTIDAD}")
# Lo que puede seguir a «jueves 13» aunque el 13 no caiga en jueves (manda el número)
R_TRAS_DIA_NUMERO = re.compile(r"\s*(?:$|[.,;:?!)]|(?:a|al|en|con|por|para|de|desde|hasta|sobre|y|es)\b)")
# Cambio de fecha: en «cambia la cena del viernes al sábado» hay dos fechas (vieja y nueva), no un intervalo
R_CAMBIO = re.compile(r"(?<!que )\b(?:(?:cambi|muev|mov(?=er|id)|retras|adelant|aplaz|traslad)\w*|pas(?!ad[oa])[ae]\w*|ha[ns]? pasado)\b")
R_DEL_AL = re.compile(r"del .+ al ")

# FECHA: de más larga a más corta; se busca por orden y lo ya cubierto no se vuelve a usar.
R_FECHAS = [re.compile(p) for p in [
    # intervalos
    rf"\bdel {_N} al {_N}(?: de (?:{RE_MES})\b)?|\bentre el {_N} y el {_N}(?: de (?:{RE_MES})\b)?",
    rf"\b(?:del|desde el|entre el) (?:{RE_DIA_SEM}) (?:al|hasta el|y el) (?:{RE_DIA_SEM})\b",
    # relativas
    rf"\bpasado {RE_MANANA}\b",
    rf"\b(?:dentro de|de aqui a) {_N} (?:dias?|semanas?|mes(?:es)?)\b|\ben {_N} (?:dias|semanas|meses)\b",
    # día de la semana con semana o número
    rf"\b(?:(?:el|del|este|al|proximo|el proximo|del proximo) )?(?:{RE_DIA_SEM}) {_SEM_VIENE}",
    R_DIA_NUMERO,
    rf"\b(?:(?:el|del|este) )?(?:{RE_DIA_SEM}) {_VIENE}\b",
    # día del mes
    rf"\b(?:(?:el|del) )?(?:dia )?(?:{_N}|primero) de? (?:{RE_MES})\b(?: (?:de|del) \d{{4}})?",
    r"\b(?:(?:el|del) )?(?:dia )?\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",
    rf"\b(?:(?:el|del) )?dia {_N}\b",
    r"\b(?:el|del) \d{1,2}\b(?![:.]\d|%| ?h\b)",
    rf"\b(?:el|del) (?:once|doce|trece|catorce|quince|dieci\w+|veint\w+|treinta(?: y uno)?)\b",
    # semanas, findes y meses
    r"\b(?:(?:el|este|del|todo el) )?(?:finde|fin de semana)(?: (?:de la semana )?(?:que viene|q viene|k viene|siguiente))?\b",
    rf"\b(?:la|esta|de esta|toda la) semana (?:{_QV}|proxima|siguiente)\b|\b(?:la )?(?:proxima|siguiente) semana\b|\b(?:esta|la) semana\b(?! pasada)",
    r"\beste mes\b|\b(?:el|del) (?:proximo mes|mes que viene)\b",
    # día de la semana y palabras sueltas
    rf"\b(?:(?:el|del|este|el proximo|proximo) )?(?:lunes|martes|miercoles|jueves|viernes|sabado|domingo|miercols|juebes|biernes|vierns|savado)\b",
    r"\b(?:de )?hoy\b|\besta (?:tarde|noche)\b|\b(?:anteayer|antes de ayer|ayer)\b",
]]
# «mañana» = día siguiente, salvo la franja («por la mañana», «x la mñn», «de la mañana», «esta mañana»)
R_MANANA = re.compile(rf"(?<!la )(?<!esta )(?<!pasado )\b(?:de )?(?<!la ){RE_MANANA}\b")
# número suelto tras «al» solo si la frase es de cambio de fecha («cambia el médico al 18»)
R_AL_NUM = re.compile(rf"\bal (\d{{1,2}})\b(?![:.]\d|%)")

# HORA
_FRANJA = rf"(?: (?:de?|por|x) la (?:tarde|noche|madrugada|{RE_MANANA})| del mediodia| ?[ap]\.? ?m\b\.?)"
_HORA_N = rf"(?:\d{{1,2}}[:.]\d{{2}}|\d{{1,2}} ?h(?:oras|s)?\b|(?:{RE_NUM_LETRAS})\b|\d{{1,2}}\b)"
_MINUTOS = rf"(?: (?:y|menos) (?:media|cuarto|{_N}\b)| (?:treinta|quince|veinte|cuarenta(?: y cinco)?|cincuenta|diez|cinco)\b| \d{{2}}\b)"
R_HORAS = [re.compile(p) for p in [
    rf"\b(?:a|sobre|hacia|desde|hasta) las? {_HORA_N}{_MINUTOS}?{_FRANJA}?(?: ?h\b)?",
    rf"\b(?:para|de|entre|x) las? {_HORA_N}{_MINUTOS}?{_FRANJA}?(?: ?h\b)?{_CANTIDAD}",
    rf"\ba ?l[as]s? {_HORA_N}{_MINUTOS}?{_FRANJA}?(?: ?h\b)?",
    rf"\blas {_HORA_N}{_MINUTOS}?{_FRANJA}?(?= *(?:$|[.,;:?!)]|y\b|en\b|con\b))",
    r"\b(?:a las? |al? )?(?:mediodia|medio dia|medianoche|media noche)\b",
    rf"\b\d{{1,2}}[:.]\d{{2}}(?: ?h\b)?{_FRANJA}?|\b\d{{1,2}} ?h\b",
    rf"\b\d{{1,2}} ?(?:[ap]\.? ?m\b\.?)|\b{_N}{_MINUTOS}? de la (?:tarde|noche|madrugada)\b",
]]

# Decimales con punto que no son horas: «aula 1.15», «versión 3.12», «12.50 euros»
R_ANTES_DECIMAL = re.compile(r"\b(?:aula|despacho|laboratorio|lab|seminario|sala|edificio|planta|puerta|campo|pista|version|python|tema"
                             r"|capitulo|apartado|seccion|ejercicio|punto) $")
R_TRAS_DECIMAL = re.compile(r" ?(?:€|%|(?:euros?|eur|km|kg|puntos?)\b)")

# ASIGNATURA (el valor lo da norm_asignatura)
R_ASIG = re.compile(r"\b(?:" + "|".join(p for _, p in ASIGNATURAS) + r")\b")

# PRIORIDAD: como mucho una por frase; «algo urgente» es un filtro de consulta, no una prioridad
R_PRIO_ALTA = re.compile(rf"(?:\bes (?:muy |super |bastante )?)?(?:{R_ALTA.pattern})")
R_NO_PRIO = re.compile(r"\b(?:algo|nada|cosas?|tareas?|lo|lo mas|que hay) (?:mas |muy )?(?:urgent|important)\w*")

# PERSONA: parentescos y nombres
PARENTESCOS = ("madre padre mama papa padres hermano hermana hermanos hermanas abuelo abuela abuelos abuelas primo prima primos "
               "primas tio tia tios tias novio novia hijo hija hijos hijas sobrino sobrina sobrinos cuñado cuñada suegro suegra "
               "suegros marido esposa esposo pareja yaya yayo").split()
# Nombres de pila frecuentes en España (conocimiento general, no sacados del corpus). Sin los que son palabras corrientes.
NOMBRES = ("javier carlos lucia marta pablo andrea elena ines dani daniel maria jose antonio manuel francisco david juan miguel "
           "alejandro alex sergio jorge luis alberto alvaro adrian diego raul ivan ruben oscar mario pedro angel victor jaime "
           "ignacio nacho fernando rafael rafa roberto hugo martin lucas mateo nicolas leo marcos samuel gonzalo guillermo "
           "gabriel enrique ramon vicente joaquin andres santiago santi tomas laura sara paula ana carmen isabel cristina "
           "raquel patricia beatriz bea silvia sofia julia irene alba claudia natalia nuria eva monica sonia teresa rocio "
           "alicia sandra marina celia noelia lorena ainhoa carla clara emma valeria martina daniela noa adriana blanca lola "
           "pilar aitana candela miriam lidia gema esther olga veronica elisa hector fran paco pepe javi edu eduardo").split()
APELLIDOS = ("garcia gonzalez rodriguez fernandez lopez martinez sanchez perez gomez jimenez ruiz hernandez diaz moreno muñoz "
             "alvarez romero gutierrez navarro torres dominguez vazquez ramos gil ramirez serrano molina morales ortega delgado "
             "castro ortiz rubio marin sanz iglesias nuñez medina garrido").split()
R_PARENT = re.compile(rf"\b(?:{'|'.join(PARENTESCOS)})\b")
R_PARENT_NOMBRE = re.compile(r"^ ([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)")           # «mi primo Dani» → solo «Dani»
R_NOMBRE = re.compile(rf"\b(?:{'|'.join(NOMBRES + APELLIDOS)})\b(?: (?:{'|'.join(APELLIDOS)})\b)?")
# nombres fuera de la lista: con mayúscula tras «con», «profesora», «doctor»… (no en frases todo en mayúsculas)
R_CON_NOMBRE = re.compile(r"\b(?:con|profesor|profesora|profe|doctor|doctora|don|doña|avisar a|llamar a|escribir a) "
                          r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,}(?: (?:y|e) [A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,})?)\b")

# LUGAR
_PROPIO = r"[A-ZÁÉÍÓÚÑ][\wáéíóúñ]*"
# sustantivos de lugar que siempre lo son (biblioteca) / solo con número (aula 1205, laboratorio 2)
R_LUGAR_NUM = re.compile(r"\b(?:aula|despacho|laboratorio|lab|seminario|sala|edificio|planta|puerta|campo|pista) \d+(?:\.\d+)?\b|\baula magna\b")
R_LUGAR_FIJO = re.compile(r"\b(?:biblioteca|biblio|polideportivo|poli|pabellon|salon de actos|centro de salud|secretaria)\b")
# sustantivos de lugar que necesitan preposición de lugar; se amplían con «de la X» o un nombre propio
_SUST = (r"gimnasio|gym|academia|cafeteria|cafe|clinica|hospital|restaurante|bar|plaza|calle|parque|estadio|facultad|uni|universidad|estacion|"
         r"aeropuerto|teatro|piscina|local|taller|centro comercial|centro|museo|oficina|residencia|tienda|auditorio|hotel|colegio|instituto|"
         r"escuela|rectorado|comedor|pizzeria|burger|playa|iglesia|notaria|ambulatorio|banco|supermercado|farmacia|aula|despacho|laboratorio|patio|pub|discoteca")
R_LUGAR_PREP = re.compile(rf"\b(?:en|al|a|hasta|desde|por) (?:(?:el|la|los|las|un|una|mi|su|nuestro|nuestra) )?((?:{_SUST})\b"
                          r"(?: (?:de (?:la |el |los |las )?|del )(?!semana|mañana|tarde|noche|hoy|lunes|martes|miercoles|jueves|viernes|sabado|domingo)\w+(?: \d+)?| \d+)?)")
R_EN = re.compile(r"\ben (?:el |los |las |un |una |(?=la ))?")
R_EN_PROPIO = re.compile(rf"\b[Ee]n (?:(?:el|los|las) )?((?:[Ll]a )?{_PROPIO}(?: (?:de(?:l| la| los| las)? )?{_PROPIO})*(?: \d+)?)")
R_EN_COMUN = re.compile(r"\ben (?:el|la|los|las) (\w+(?: de (?:la |el |los |las )?\w+)?(?: \d+)?)\b")
# «en la agenda», «en el oculista»… no se anotan como LUGAR en train
NO_LUGAR = set(("agenda lista correo moodle pendientes tareas calendario semana mañana tarde noche dia mes peluqueria oculista medico "
                "dentista fisio examen clase reunion fiesta curso ordenador metro bus coche tren movil grupo punto momento total "
                "cumple cumpleaños cena comida parcial entrega practica").split())
_agenda_lugares = None


def _lugares_agenda():
    """Lugares que ya están en la agenda (aula 1205, WiZink Center…), del más largo al más corto, y sus nombres propios."""
    global _agenda_lugares
    if _agenda_lugares is None:
        ls = {plano(a["lugar"]) for a in cargar(os.path.join(AQUI, "agenda.jsonl")) if a.get("lugar")}
        ls = {l for l in ls if not l.startswith("casa de")}
        ls |= {"wizink"}                                    # nombre corto de «WiZink Center» (tr/g de mi_train)
        _agenda_lugares = re.compile(r"\b(?:" + "|".join(re.escape(l) for l in sorted(ls, key=len, reverse=True)) + r")\b")
    return _agenda_lugares


class _Huecos:
    """Caracteres aún sin asignar: evita que dos entidades se solapen (gana la que se busca primero)."""

    def __init__(self, texto):
        self.libre = [True] * len(texto)
        self.ents = []
        self.texto = texto

    def poner(self, tipo, i, j):
        while i < j and self.texto[i].isspace():
            i += 1
        while j > i and (self.texto[j - 1].isspace() or self.texto[j - 1] in ",;"):
            j -= 1
        if i < j and all(self.libre[i:j]):
            self.libre[i:j] = [False] * (j - i)
            self.ents.append(_entidad(self.texto, tipo, i, j))
            return True
        return False


def _es_dia_numero(t, m):
    """«martes 17» es una fecha si ese día cae en martes; si no, solo si lo que sigue no es un nombre («sábado 3 amigos»)."""
    valor, dia = norm_fecha(m.group(0)), re.search(RE_DIA_SEM, m.group(0)).group(0)
    coincide = valor and dt.date.fromisoformat(valor).weekday() == DIAS.index(ALIAS_DIAS.get(dia, dia))
    return bool(coincide or " de " in m.group(0) or R_TRAS_DIA_NUMERO.match(t, m.end()))


def _fechas(h, t):
    cambio = R_CAMBIO.search(t)
    for r in R_FECHAS:
        for m in r.finditer(t):
            if cambio and R_DEL_AL.match(m.group(0)) or r is R_DIA_NUMERO and not _es_dia_numero(t, m):
                continue
            if norm_fecha(m.group(0)):
                h.poner("FECHA", *m.span())
    for m in R_MANANA.finditer(t):
        h.poner("FECHA", *m.span())
    for m in R_AL_NUM.finditer(t):
        h.poner("FECHA", *m.span(1))


def _horas(h, t):
    for r in R_HORAS:
        for m in r.finditer(t):
            if re.match(r"\d+\.", m.group(0)) and (R_ANTES_DECIMAL.search(t[:m.start()]) or R_TRAS_DECIMAL.match(t, m.end())):
                continue
            if normalizar_entidad("HORA", m.group(0), t):
                h.poner("HORA", *m.span())


def _asignaturas(h, t):
    for m in R_ASIG.finditer(t):
        h.poner("ASIGNATURA", *m.span())


def _prioridad(h, t):
    m = R_BAJA.search(t)
    if not m:
        m = None if R_NO_PRIO.search(t) else R_PRIO_ALTA.search(t)
    if m:
        h.poner("PRIORIDAD", *m.span())


def _parentescos(h, t):
    for m in R_PARENT.finditer(t):
        n = R_PARENT_NOMBRE.match(h.texto[m.end():])
        if n and not h.texto.isupper():
            h.poner("PERSONA", m.end() + n.start(1), m.end() + n.end(1))
        else:
            h.poner("PERSONA", *m.span())


def _nombres(h, t):
    for m in R_NOMBRE.finditer(t):
        h.poner("PERSONA", *m.span())
    if not h.texto.isupper():
        for m in R_CON_NOMBRE.finditer(h.texto):
            i = m.start(1)
            for parte in re.split(r"( (?:y|e) )", m.group(1)):
                if parte not in (" y ", " e "):
                    h.poner("PERSONA", i, i + len(parte))
                i += len(parte)


def _lugares(h, t):
    for r in (R_LUGAR_NUM, _lugares_agenda()):
        for m in r.finditer(t):
            h.poner("LUGAR", *m.span())
    if not h.texto.isupper():
        for m in R_LUGAR_PREP.finditer(t):           # sustantivo + nombre propio: «clínica Vitalia», «plaza Mayor»
            if plano(m.group(1)).split()[0] in NO_LUGAR or re.search(r"\bapuntar\w* (?:al|a la)\b", t[:m.end()]):
                continue
            j = m.end(1)
            extra = re.match(rf"(?: {_PROPIO})+", h.texto[j:])
            h.poner("LUGAR", m.start(1), j + (extra.end() if extra else 0))
        for m in R_EN_PROPIO.finditer(h.texto):
            if plano(m.group(1)).split()[0] not in NO_LUGAR:
                h.poner("LUGAR", *m.span(1))
    else:
        for m in R_LUGAR_PREP.finditer(t):
            h.poner("LUGAR", *m.span(1))
    for m in R_EN_COMUN.finditer(t):
        if m.group(1).split()[0] not in NO_LUGAR:
            h.poner("LUGAR", *m.span(1))
    for m in R_LUGAR_FIJO.finditer(t):
        h.poner("LUGAR", *m.span())


_BLOQUES = {"FECHA": _fechas, "HORA": _horas, "ASIGNATURA": _asignaturas, "PRIORIDAD": _prioridad}


def _ordenar(ents):
    return sorted(ents, key=lambda e: e["inicio"])


def extraer_reglas(texto):
    """B1. El orden resuelve los solapes: prioridad y fecha antes que hora, asignatura antes que persona y lugar.
    Las posiciones son las del texto en NFC (si ya lo estaba, las del original)."""
    texto = nfc(texto)
    t, h = plano(texto), _Huecos(texto)
    for f in (_prioridad, _fechas, _horas, _asignaturas):
        f(h, t)
    _lugares(h, t)
    _parentescos(h, t)
    _nombres(h, t)
    return _ordenar(h.ents)


# ---------------------------------------------------------------------------
# B2 · NER de spaCy para PERSONA (PER) y LUGAR (LOC) + reglas de B1 para el resto
# ---------------------------------------------------------------------------
def extraer_spacy(texto, completar=False):
    """completar=False: PERSONA y LUGAR solo con spaCy. completar=True: además, parentescos por lista y LUGAR con
    las reglas de B1 (spaCy apenas detecta nuestros lugares, ver el notebook 1)."""
    from utilidades import _nlp
    texto = nfc(texto)
    t, h = plano(texto), _Huecos(texto)
    for f in (_prioridad, _fechas, _horas, _asignaturas):
        f(h, t)
    if completar:
        _lugares(h, t)
        _parentescos(h, t)
    for e in _nlp()(texto).ents:
        if e.label_ == "PER":
            h.poner("PERSONA", e.start_char, e.end_char)
        elif e.label_ == "LOC" and not completar:
            h.poner("LUGAR", e.start_char, e.end_char)
    return _ordenar(h.ents)


# ---------------------------------------------------------------------------
# B3 · Embeddings de BETO (sin ajustar) + clasificador de etiquetas BIO por subpalabra
# ---------------------------------------------------------------------------
MODELO_BETO = "dccuchile/bert-base-spanish-wwm-cased"
ETIQUETAS_BIO = ["O"] + [f"{p}-{t}" for t in TIPOS for p in "BI"]
_beto = None
_vec = {}          # texto → (offsets, {"ultima": matriz, "media4": matriz}): cada frase se codifica una sola vez


def _cargar_beto():
    global _beto
    if _beto is None:
        import torch
        from transformers import AutoModel, AutoTokenizer, logging
        logging.set_verbosity_error()        # avisa de que se descarta la cabeza de MLM: es lo que queremos
        _beto = (AutoTokenizer.from_pretrained(MODELO_BETO), AutoModel.from_pretrained(MODELO_BETO).eval(), torch)
    return _beto


def codificar_beto(texto):
    """Devuelve (offsets, vectores): posiciones de cada subpalabra en el texto y sus vectores de 768 dimensiones, de
    la última capa («ultima») y de la media de las cuatro últimas («media4»). BETO no se ajusta: se codifica en CPU."""
    if texto not in _vec:
        tok, modelo, torch = _cargar_beto()
        x = tok(texto, return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=256)
        off = x.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            capas = modelo(**x, output_hidden_states=True).hidden_states
        usar = [i for i, (a, b) in enumerate(off) if b > a]           # sin [CLS] ni [SEP]
        _vec[texto] = ([tuple(off[i]) for i in usar],
                       {"ultima": capas[-1][0, usar].numpy().astype(np.float32),
                        "media4": torch.stack(capas[-4:]).mean(0)[0, usar].numpy().astype(np.float32)})
    return _vec[texto]


def etiquetas_bio(offsets, entidades):
    """Etiqueta BIO de cada subpalabra a partir de las posiciones inicio/fin de las entidades."""
    y = ["O"] * len(offsets)
    for e in entidades:
        dentro = [k for k, (a, b) in enumerate(offsets) if a < e["fin"] and b > e["inicio"]]
        for n, k in enumerate(dentro):
            y[k] = ("B-" if n == 0 else "I-") + e["tipo"]
    return y


def decodificar_bio(texto, offsets, y):
    """Etiquetas → entidades. Manda la primera subpalabra de cada palabra (evita partir palabras); una I- sin su B-
    delante abre entidad, y una B- del mismo tipo abre otra nueva."""
    palabras = []                                            # (inicio, fin, etiqueta de su primera subpalabra)
    for (a, b), e in zip(offsets, y):
        if palabras and palabras[-1][1] == a and texto[a:a + 1].isalnum() and texto[a - 1:a].isalnum():
            palabras[-1] = (palabras[-1][0], b, palabras[-1][2])
        else:
            palabras.append((a, b, e))
    spans = []
    for a, b, e in palabras:
        if e == "O":
            spans.append(None)
        elif e[0] == "I" and spans and spans[-1] and spans[-1][0] == e[2:]:
            spans[-1][2] = b
        else:
            spans.append([e[2:], a, b])
    return [_entidad(texto, t, a, b) for t, a, b in (s for s in spans if s)
            if any(c.isalnum() for c in texto[a:b])]


class ModeloBIO:
    """Clasificador de scikit-learn sobre los vectores de BETO. No guarda BETO dentro (el .joblib solo lleva el clasificador)."""

    def __init__(self, clasificador="mlp", capa="media4", **params):
        self.clasificador, self.capa, self.params = clasificador, capa, params

    def _crear(self):
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.neural_network import MLPClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        if self.clasificador == "mlp":
            return make_pipeline(StandardScaler(), MLPClassifier(**{**dict(hidden_layer_sizes=(256,), alpha=1.0, max_iter=200,
                                                                           random_state=SEMILLA), **self.params}))
        return RandomForestClassifier(**{**dict(n_estimators=300, n_jobs=-1, random_state=SEMILLA), **self.params})

    def fit(self, corpus):
        X, y = [], []
        for x in corpus:
            off, V = codificar_beto(x["texto"])
            X.append(V[self.capa]); y += etiquetas_bio(off, x["entidades"])
        self.modelo_ = self._crear().fit(np.vstack(X), y)
        if self.clasificador == "rf":
            self.modelo_.n_jobs = 1      # se predice frase a frase: repartir tan poco trabajo entre hilos es más lento
        return self

    def extraer(self, texto):
        texto = nfc(texto)
        off, V = codificar_beto(texto)
        if not off:
            return []
        return decodificar_bio(texto, off, list(self.modelo_.predict(V[self.capa])))


# ---------------------------------------------------------------------------
# B4 · LLM con salida JSON (Qwen2.5-1.5B-Instruct, llm.py)
# ---------------------------------------------------------------------------
def _calendario():
    dias = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
    return "; ".join(f"{dias[(HOY + dt.timedelta(days=k)).weekday()]} {(HOY + dt.timedelta(days=k)).isoformat()}" for k in range(1, 14))


SISTEMA_EXTRACCION = (
    f"Eres el extractor de entidades de un asistente de agenda en español. Hoy es lunes {HOY.isoformat()}. "
    f"Calendario: {_calendario()}.\n"
    "Extrae del mensaje SOLO estas entidades, copiando el texto tal como aparece:\n"
    "- FECHA: valor AAAA-MM-DD, o intervalo inicio/fin. «el jueves» es el próximo jueves; «el jueves de la semana que viene», el siguiente; "
    "«esta semana» = 2026-02-09/2026-02-15; «el finde» = 2026-02-14/2026-02-15; «la semana que viene» = 2026-02-16/2026-02-22.\n"
    "- HORA: valor HH:MM. Sin más datos, de 1 a 7 es por la tarde («a las 5» = 17:00) y de 8 a 12 por la mañana, salvo contexto "
    "(«cena a las 9» = 21:00); «a mediodía» = 14:00. «por la tarde» no es HORA.\n"
    "- LUGAR: el sitio sin la preposición. Sin valor.\n"
    "- PERSONA: nombres propios y parentescos sin el posesivo («mi madre» → «madre»). Sin valor.\n"
    "- ASIGNATURA: valor PLN, Redes, Estadística, Bases de Datos, Álgebra o TFG.\n"
    "- PRIORIDAD: valor alta («urgente», «es importante», «corre prisa») o baja («sin prisa», «cuando puedas»).\n"
    "Si el mensaje no trata de la agenda (el tiempo, saludos, preguntas generales) o no hay entidades, devuelve [].\n"
    'Responde SOLO con una lista JSON de objetos {"tipo", "texto", "valor"}, sin explicaciones.'
)


def json_entidades(entidades):
    """Formato de salida que se le enseña al LLM en los ejemplos."""
    return json.dumps([{k: e[k] for k in ("tipo", "texto", "valor") if e.get(k) is not None} for e in entidades], ensure_ascii=False)


def ejemplos_json(corpus, n, semilla=SEMILLA):
    """n ejemplos few-shot de `corpus` (siempre mi_train): elección voraz que equilibra los tipos de entidad, con una
    de cada cuatro frases sin entidades (para que aprenda a devolver [])."""
    import random
    rnd = random.Random(semilla)
    con = [x for x in corpus if x["entidades"]]; sin = [x for x in corpus if not x["entidades"]]
    rnd.shuffle(con); rnd.shuffle(sin)
    vistos = {t: 0 for t in TIPOS}
    out = []
    for k in range(n):
        if k % 4 == 3:
            out.append(sin.pop())
            continue
        mejor = max(con, key=lambda x: sum(1 / (1 + vistos[t]) for t in {e["tipo"] for e in x["entidades"]}) / (1 + 0.15 * len(x["entidades"])))
        con.remove(mejor)
        for e in mejor["entidades"]:
            vistos[e["tipo"]] += 1
        out.append(mejor)
    return [(x["texto"], json_entidades(x["entidades"])) for x in out]


def mensajes_extraccion(texto, ejemplos=None):
    m = [{"role": "system", "content": SISTEMA_EXTRACCION}]
    for t, r in ejemplos or []:
        m += [{"role": "user", "content": t}, {"role": "assistant", "content": r}]
    return m + [{"role": "user", "content": texto}]


def parsear_json(respuesta):
    """Devuelve (lista de objetos, estado): «ok» (JSON válido), «parche» (recuperado objeto a objeto) o «invalido»."""
    r = re.sub(r"```(?:json)?", "", respuesta).strip()
    m = re.search(r"\[.*\]", r, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            return [e for e in d if isinstance(e, dict)], "ok"
        except json.JSONDecodeError:
            pass
    objs = []
    for s in re.findall(r"\{[^{}]*\}", r):
        try:
            o = json.loads(s)
            if isinstance(o, dict):
                objs.append(o)
        except json.JSONDecodeError:
            pass
    return (objs, "parche") if objs else ([], "invalido")


MAX_TOKENS_B4 = 320


def extraer_llm(texto, ejemplos=None, renormalizar=False):
    """B4. Devuelve (entidades, info). Valida el JSON, descarta los tipos inválidos y las alucinaciones (trozos que no
    están en la frase) y los cuenta en info. renormalizar=True sustituye el valor del LLM por el de normalizacion.py."""
    from llm import generar
    texto = nfc(texto)
    cruda = generar(mensajes_extraccion(texto, ejemplos), max_tokens=MAX_TOKENS_B4)
    objs, estado = parsear_json(cruda)
    info = {"estado": estado, "tipos_invalidos": 0, "alucinaciones": 0, "valores_invalidos": 0,
            "trozos_alucinados": [], "cruda": cruda}
    t, ents, usados = plano(texto), [], []
    for o in objs:
        tipo, trozo = str(o.get("tipo", "")).upper().strip(), str(o.get("texto", "")).strip()
        if tipo not in TIPOS:
            info["tipos_invalidos"] += 1
            continue
        i = t.find(plano(trozo)) if trozo else -1
        if i < 0:
            info["alucinaciones"] += 1
            info["trozos_alucinados"].append((tipo, trozo))
            continue
        e = {"tipo": tipo, "texto": texto[i:i + len(trozo)], "inicio": i, "fin": i + len(trozo)}
        if tipo in CON_VALOR:
            v = normalizar_entidad(tipo, trozo, texto) if renormalizar else o.get("valor")
            if not v:
                info["valores_invalidos"] += 1
                continue
            e["valor"] = str(v)
        if (tipo, i) not in usados:
            usados.append((tipo, i)); ents.append(e)
    return _ordenar(ents), info


# ---------------------------------------------------------------------------
# Medidas por separado: detección del trozo y normalización del valor
# ---------------------------------------------------------------------------
def _clave_trozo(e):
    from evaluar import _norm_texto            # la misma normalización de texto que usa evaluar.py en PERSONA y LUGAR
    return (e["tipo"], _norm_texto(e["texto"]))


def f1_deteccion(oro, pred):
    """F1 micro comparando solo (tipo, trozo), sin el valor."""
    from collections import Counter
    P = {p["id"]: p["entidades"] for p in pred}
    tp = fp = fn = 0
    for o in oro:
        g, s = Counter(map(_clave_trozo, o["entidades"])), Counter(map(_clave_trozo, P.get(o["id"], [])))
        c = sum((g & s).values())
        tp, fp, fn = tp + c, fp + sum(s.values()) - c, fn + sum(g.values()) - c
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def acierto_normalizacion(oro, pred):
    """De los trozos con valor bien detectados, (cuántos llevan el valor correcto, cuántos son)."""
    P = {p["id"]: p["entidades"] for p in pred}
    ok = n = 0
    for o in oro:
        quedan = [e for e in P.get(o["id"], []) if e["tipo"] in CON_VALOR]
        for g in (e for e in o["entidades"] if e["tipo"] in CON_VALOR):
            p = next((e for e in quedan if _clave_trozo(e) == _clave_trozo(g)), None)
            if p:
                quedan.remove(p)
                n += 1; ok += p.get("valor") == g["valor"]
    return ok, n


# ---------------------------------------------------------------------------
# Convención del enunciado: en las frases «otro» no se anotan entidades
# ---------------------------------------------------------------------------
def filtrar_otro(entidades, intencion):
    return [] if intencion == "otro" else entidades


def extraer_entidades(texto, intencion=None):
    """Enfoque elegido (fase 4): B1, sin entidades si la intención es «otro» (tarea A)."""
    if intencion is None:
        from tarea_a import predecir_intencion
        intencion = predecir_intencion(texto)
    return filtrar_otro(extraer_reglas(texto), intencion)

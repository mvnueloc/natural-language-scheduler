"""Normalización del valor de las entidades (tarea B). La comparten B1–B3 y el asistente.

- norm_fecha(trozo)          «el jueves» → "2026-02-12"; «esta semana» → "2026-02-09/2026-02-15"
- norm_hora(trozo, frase)    «a las 5» → "17:00"; «a las 9» en «ceno con Marta a las 9» → "21:00"
- norm_asignatura(trozo)     «bbdd» → "Bases de Datos"
- norm_prioridad(trozo)      «corre prisa» → "alta"; «no es urgente» → "baja"
- normalizar_entidad(tipo, trozo, frase) → el valor según el tipo (None en PERSONA y LUGAR, que no llevan valor)

Detectar el trozo es otro problema (tarea_b.py): aquí el trozo ya viene dado. Si no se reconoce, devuelven None.
Las convenciones son las del enunciado; lo que no fija se ha decidido mirando solo mi_train.jsonl.
`python normalizacion.py` ejecuta las pruebas.
"""
import calendar, datetime as dt, re

from utilidades import HOY, NUMEROS, nfc, sin_tildes

DIAS = ["lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
         "noviembre", "diciembre"]
# Grafías alternativas (abreviaturas y faltas frecuentes) de los días de la semana
ALIAS_DIAS = {"lun": "lunes", "mart": "martes", "mier": "miercoles", "mierc": "miercoles", "miercols": "miercoles",
              "juev": "jueves", "juebes": "jueves", "vier": "viernes", "biernes": "viernes", "vierns": "viernes",
              "sab": "sabado", "savado": "sabado", "dom": "domingo"}

# Números con letras que admitimos en fechas y horas (los de utilidades.py, más «uno» y los compuestos)
_LETRAS = {**{k: v for k, v in NUMEROS.items()}, "un": 1, "uno": 1, "una": 1, "treinta y uno": 31, "cuarenta": 40,
           "cuarenta y cinco": 45, "cincuenta": 50}
RE_NUM_LETRAS = "|".join(sorted(_LETRAS, key=len, reverse=True))
RE_DIA_SEM = "|".join(sorted(DIAS + list(ALIAS_DIAS), key=len, reverse=True))
RE_MES = "|".join(MESES + ["setiembre", "ene", "feb", "abr", "jun", "jul", "ago", "sept", "oct", "nov", "dic"])
RE_MANANA = r"(?:mañana|manana|mañna|mñna|mñn|mnn|mna)"


def plano(t):
    """Minúsculas y sin tildes conservando la LONGITUD (cada carácter se sustituye por uno): las posiciones que
    se encuentran en plano(t) valen también para t. Conserva la ñ, como sin_tildes."""
    out = []
    for c in t:
        p = sin_tildes(c).lower()
        out.append(p if len(p) == 1 else c)
    return "".join(out)


def _limpio(t):
    t = re.sub(r"[¿?¡!,;]", " ", plano(nfc(t)))
    for abrev, forma in (("d", "de"), ("q|k|ke", "que"), ("x", "por"), ("sem", "semana")):     # mensajería
        t = re.sub(rf"\b(?:{abrev})\b", forma, t)
    return re.sub(r"\s+", " ", t).strip()


def _num(s):
    s = s.strip()
    return int(s) if s.isdigit() else _LETRAS.get(s)


# ---------------------------------------------------------------------------
# FECHA
# ---------------------------------------------------------------------------
def _iso(d):
    return d.isoformat()


def _intervalo(a, b):
    return f"{a.isoformat()}/{b.isoformat()}"


def _lunes(d):
    return d - dt.timedelta(days=d.weekday())


def _proximo_dia_semana(i, desde):
    """Próximo día de la semana i (0 = lunes) POSTERIOR a `desde`: «el lunes», dicho un lunes, es dentro de 7 días."""
    return desde + dt.timedelta(days=(i - desde.weekday() - 1) % 7 + 1)


def _proximo_dia_mes(n, desde):
    """Próxima fecha posterior a `desde` cuyo día del mes es n («el 20», «el 3» → 3 de marzo)."""
    a, m = desde.year, desde.month
    for _ in range(12):
        if 1 <= n <= calendar.monthrange(a, m)[1] and dt.date(a, m, n) > desde:
            return dt.date(a, m, n)
        a, m = (a + 1, 1) if m == 12 else (a, m + 1)
    return None


def _dia_mes(n, mes, desde, anio=None):
    """Día n del mes `mes`: el de este año, o el del siguiente si ya ha pasado."""
    for a in [anio] if anio else [desde.year, desde.year + 1]:
        try:
            d = dt.date(a, mes, n)
        except ValueError:
            continue
        if anio or d >= desde:
            return d
    return None


def _indice_mes(s):
    s = "septiembre" if s.startswith(("set", "sep")) else s
    return next(i + 1 for i, m in enumerate(MESES) if m.startswith(s))


def norm_fecha(trozo, hoy=HOY):
    """Devuelve "AAAA-MM-DD", un intervalo "inicio/fin" o None. El orden importa: de lo más específico a lo más general."""
    t = _limpio(trozo)
    lunes = _lunes(hoy)
    sem = dt.timedelta(days=7)

    # intervalos «del 16 al 20», «del lunes al miércoles», «entre el 16 y el 20 de febrero»
    m = re.fullmatch(r"(?:del?|desde el|entre el|entre)\s+(.+?)\s+(?:al|hasta el|y el|y|a)\s+(.+)", t)
    if m:
        b = norm_fecha(m.group(2), hoy)
        mes = re.search(rf"\bde (?:{RE_MES})\b", m.group(2))
        a = norm_fecha(m.group(1) + (" " + mes.group(0) if mes and re.fullmatch(r"\d+|\w+", m.group(1))
                                     and m.group(1) not in DIAS else ""), hoy)
        if a and b and "/" not in a + b:
            a, b = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
            if b < a and any(d in m.group(2) for d in DIAS):      # «del viernes al lunes»: el lunes siguiente
                b += sem
            return _intervalo(a, b) if a <= b else None

    t = re.sub(r"^(?:para|antes|hasta|desde|por)\s+", "", t)

    # relativas sencillas
    if re.search(rf"\bpasado {RE_MANANA}\b", t):
        return _iso(hoy + dt.timedelta(days=2))
    if re.search(r"\bhoy\b|\besta (?:tarde|noche|mañana|manana)\b", t):
        return _iso(hoy)
    if re.search(r"\b(?:anteayer|antes de ayer)\b", t):
        return _iso(hoy - dt.timedelta(days=2))
    if re.search(r"\bayer\b", t):
        return _iso(hoy - dt.timedelta(days=1))
    m = re.search(rf"\b(?:dentro de|de aqui a|en)\s+(\d+|{RE_NUM_LETRAS})\s+(dia|semana|mes)(?:e?s)?\b", t)
    if m:
        n = _num(m.group(1))
        if m.group(2) == "mes":
            k = hoy.month - 1 + n
            a, me = hoy.year + k // 12, k % 12 + 1
            return _iso(dt.date(a, me, min(hoy.day, calendar.monthrange(a, me)[1])))
        return _iso(hoy + dt.timedelta(days=n * (7 if m.group(2) == "semana" else 1)))
    if re.fullmatch(rf"(?:de |el |la )?{RE_MANANA}", t):
        return _iso(hoy + dt.timedelta(days=1))

    # día del mes con mes: «el 20 de febrero», «20/02/2026», «el 1 de marzo», «martes 17 de febrero»
    m = re.search(rf"\b(\d{{1,2}}|primero|{RE_NUM_LETRAS})\s+(?:de\s+)?({RE_MES})\b(?:\s+(?:de\s+|del\s+)?(\d{{4}}))?", t)
    if m:
        n = 1 if m.group(1) == "primero" else _num(m.group(1))
        d = _dia_mes(n, _indice_mes(m.group(2)), hoy, int(m.group(3)) if m.group(3) else None)
        return _iso(d) if d else None
    m = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{4}|\d{2}))?\b", t)
    if m and 1 <= int(m.group(2)) <= 12:
        a = m.group(3)
        d = _dia_mes(int(m.group(1)), int(m.group(2)), hoy, None if not a else int(a) if len(a) == 4 else 2000 + int(a))
        return _iso(d) if d else None
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", t)
    if m:
        return m.group(0)

    siguiente = re.search(r"\bsemana (?:que viene|proxima|siguiente)\b|\b(?:proxima|siguiente) semana\b|\bsemana q viene\b", t)
    subsiguiente = re.search(r"\bsemana (?:siguiente a la|despues de la) (?:semana )?que viene\b|\bde dos semanas\b", t)
    base = lunes + sem * (2 if subsiguiente else 1 if siguiente else 0)

    # fin de semana (antes que «semana»)
    if re.search(r"\bfinde\b|\bfin de semana\b", t):
        if re.search(r"\b(?:finde|fin de semana) (?:de la semana que viene|siguiente)\b", t):
            return _intervalo(lunes + sem + dt.timedelta(days=5), lunes + sem + dt.timedelta(days=6))
        return _intervalo(lunes + dt.timedelta(days=5), lunes + dt.timedelta(days=6))

    # día de la semana: con número manda el número («martes 17»), si no la semana indicada o el próximo
    m = re.search(rf"\b({RE_DIA_SEM})\b", t)
    if m:
        i = DIAS.index(ALIAS_DIAS.get(m.group(1), m.group(1)))
        n = re.search(rf"\b(?:{RE_DIA_SEM})\s+(?:dia\s+)?(\d{{1,2}}|{RE_NUM_LETRAS})\b", t)
        if n and 1 <= (_num(n.group(1)) or 0) <= 31:
            d = _proximo_dia_mes(_num(n.group(1)), hoy)
            return _iso(d) if d else None
        if siguiente or subsiguiente:
            return _iso(base + dt.timedelta(days=i))
        return _iso(_proximo_dia_semana(i, hoy))

    # semanas y meses completos
    if re.search(r"\bsemana\b", t):
        return _intervalo(base, base + dt.timedelta(days=6))
    if re.search(r"\bmes\b", t):
        a, me = hoy.year, hoy.month
        if re.search(r"\bque viene\b|\bproximo\b|\bsiguiente\b", t):
            a, me = (a + 1, 1) if me == 12 else (a, me + 1)
        return _intervalo(dt.date(a, me, 1), dt.date(a, me, calendar.monthrange(a, me)[1]))

    # día del mes a secas: «el 20», «del 28», «día veinte», «18»
    m = re.fullmatch(rf"(?:el |del |al |a )?(?:dia )?(\d{{1,2}}|{RE_NUM_LETRAS})", t)
    if m and 1 <= (_num(m.group(1)) or 0) <= 31:
        d = _proximo_dia_mes(_num(m.group(1)), hoy)
        return _iso(d) if d else None
    if re.search(rf"\b{RE_MANANA}\b", t):
        return _iso(hoy + dt.timedelta(days=1))
    return None


# ---------------------------------------------------------------------------
# HORA
# ---------------------------------------------------------------------------
# Actividades nocturnas: de 8 a 11 sin indicación se entienden por la noche («cena a las 9» → 21:00, enunciado)
R_NOCHE = re.compile(r"\bcen(?:a|o|as|ar|amos|emos|ita)\b|\bfiest\w*|\bcumple\w*|\bcine\b|\bpelicula\b|\bconcierto\b|\bcopas\b"
                     r"|\bdiscoteca\b|\bteatro\b|\bde noche\b|\b(?:por|x|esta|en) ?(?:la)? noche\b")
R_TARDE = re.compile(r"\b(?:por|x|esta) ?(?:la)? tarde\b|\bmeriend\w*|\bmerend\w*")
R_MANANERO = re.compile(rf"\b(?:por|x) la {RE_MANANA}\b|\besta {RE_MANANA}\b|\bdesayun\w*|\bmadrug\w*")


def norm_hora(trozo, frase=""):
    """Devuelve "HH:MM" o None. `frase` aporta el contexto cuando el trozo no dice si es mañana, tarde o noche."""
    t = _limpio(trozo)
    ctx = _limpio(frase)
    if re.search(r"\bmedio ?dia\b", t) and not re.search(rf"\b(?:\d{{1,2}}|{RE_NUM_LETRAS})\b", t):
        return "14:00"                                           # con número («a la 1 del mediodía») manda el número
    if re.search(r"\bmedianoche\b|\bmedia noche\b", t):
        return "00:00"
    m = re.search(rf"(\d{{1,2}})[:.](\d{{2}})", t) or re.search(r"\b(\d{1,2})\s?h(?:oras?|s)?\s?(\d{2})?\b", t)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
    else:
        m = re.search(rf"\b(\d{{1,2}}|{RE_NUM_LETRAS})\b", t)
        if not m:
            return None
        h, mi = _num(m.group(1)), 0
        resto = t[m.end():]
        if re.match(r"\s+y media\b", resto):
            mi = 30
        elif re.match(r"\s+y cuarto\b", resto):
            mi = 15
        elif re.match(r"\s+menos cuarto\b", resto):
            h, mi = h - 1, 45
        else:
            n = re.match(rf"\s+(y|menos)?\s*(\d{{1,2}}|{RE_NUM_LETRAS})\b", resto)
            if n:
                k = _num(n.group(2))
                h, mi = (h - 1, 60 - k) if n.group(1) == "menos" else (h, k)
    if h is None or not (0 <= h <= 24 and 0 <= mi <= 59):
        return None
    reloj_24 = m.group(1).startswith("0")                        # «00:30», «07:30»: con cero delante ya es de 24 horas
    h_dicha = h + 1 if re.search(r"\bmenos\b", t) else h        # «1 menos cuarto» sigue siendo de tarde aunque h = 0
    if h == 24:
        h = 0
    elif h_dicha <= 12:
        if re.search(r"\bde la tarde\b|\bde la trde\b|\bp\.? ?m\b", t):
            h = h + 12 if h < 12 else h
        elif re.search(r"\b(?:de la|x la|por la) noche\b", t):
            h = 0 if h == 12 else h + 12 if h >= 6 else h        # «12 de la noche» = 00:00; «2 de la noche» = 02:00
        elif re.search(rf"\bde la (?:{RE_MANANA}|madrugada)\b|\ba\.? ?m\b", t):
            h = 0 if h == 12 and "madrugada" in t else h
        elif re.search(r"\bdel medio ?dia\b", t):
            h = h + 12 if h < 11 else h
        elif h_dicha <= 7:                                       # sin indicación: de 1 a 7, por la tarde
            h = h if reloj_24 or R_MANANERO.search(ctx) else h + 12
        elif h_dicha <= 11 and (R_NOCHE.search(ctx) or R_TARDE.search(ctx)):   # de 8 a 12, mañana salvo contexto
            h += 12
    return f"{h:02d}:{mi:02d}"


# ---------------------------------------------------------------------------
# ASIGNATURA y PRIORIDAD
# ---------------------------------------------------------------------------
ASIGNATURAS = [("PLN", r"pln|procesamiento (?:del?|de) lenguaje(?: natural)?|lenguaje natural"),
               ("Redes", r"redes(?! (?:sociales|neuronales))"),
               ("Estadística", r"estadistica"),
               ("Bases de Datos", r"bases? de datos|bb ?dd|bd"),
               ("Álgebra", r"algebra"),
               ("TFG", r"tfg|trabajo (?:de )?fin de grado")]


def norm_asignatura(trozo):
    t = _limpio(trozo)
    return next((v for v, p in ASIGNATURAS if re.search(rf"\b(?:{p})\b", t)), None)


R_BAJA = re.compile(r"\bsin (?:ninguna )?(?:prisas?|agobios?|urgencia)\b|\bno (?:me |te |nos |le )?(?:corre|hay|tengo|tiene) (?:mucha |ninguna )?prisa\b"
                    r"|\bno es (?:muy |nada |tan )?(?:urgente|importante|prioritario)\b|\bcuando (?:puedas?|pueda|tengas? (?:un rato|tiempo))\b"
                    r"|\bprioridad baja\b|\bbaja prioridad\b")
R_ALTA = re.compile(r"\burgent\w*|\burge\b|\bimportant\w*|\bcorre (?:mucha )?prisa\b|\blo antes posible\b|\bcuanto antes\b"
                    r"|\bprioritari[oa]\b|\bprioridad alta\b|\balta prioridad\b|\b(?:hay|con|tengo) (?:mucha )?prisa\b")


def norm_prioridad(trozo):
    t = _limpio(trozo)
    return "baja" if R_BAJA.search(t) else "alta" if R_ALTA.search(t) else None


def normalizar_entidad(tipo, trozo, frase=""):
    if tipo == "FECHA":
        return norm_fecha(trozo)
    if tipo == "HORA":
        return norm_hora(trozo, frase)
    if tipo == "ASIGNATURA":
        return norm_asignatura(trozo)
    if tipo == "PRIORIDAD":
        return norm_prioridad(trozo)
    return None


# ---------------------------------------------------------------------------
# Pruebas de las convenciones (enunciado y casos límite)
# ---------------------------------------------------------------------------
PRUEBAS_FECHA = {
    "hoy": "2026-02-09", "mañana": "2026-02-10", "mñn": "2026-02-10", "de mañana": "2026-02-10", "pasado mañana": "2026-02-11",
    "el jueves": "2026-02-12", "El lunes": "2026-02-16", "EL MIÉRCOLES": "2026-02-11", "del domingo": "2026-02-15",
    "este viernes": "2026-02-13", "el lunes que viene": "2026-02-16", "el jueves de la semana que viene": "2026-02-19",
    "el lunes de la próxima semana": "2026-02-16", "el 20": "2026-02-20", "18": "2026-02-18", "el 3": "2026-03-03",
    "día veintitrés": "2026-02-23", "el 20 de febrero": "2026-02-20", "el 3 de marzo": "2026-03-03", "martes 17": "2026-02-17",
    "el 15/02": "2026-02-15", "el 1 de enero": "2027-01-01", "dentro de tres días": "2026-02-12", "Dentro de una semana": "2026-02-16",
    "dentro de dos semanas": "2026-02-23", "dentro de un mes": "2026-03-09", "esta semana": "2026-02-09/2026-02-15",
    "la semana": "2026-02-09/2026-02-15", "el finde": "2026-02-14/2026-02-15", "fin de semana": "2026-02-14/2026-02-15",
    "la semana que viene": "2026-02-16/2026-02-22", "del 16 al 20": "2026-02-16/2026-02-20",
    "del 2 al 6 de marzo": "2026-03-02/2026-03-06", "del viernes al lunes": "2026-02-13/2026-02-16",
    "desde el lunes hasta el miércoles": "2026-02-16/2026-02-18",
    "el jueves d la sem q viene": "2026-02-19", "el 20 d febrero": "2026-02-20",
    "este mes": "2026-02-01/2026-02-28", "el mes que viene": "2026-03-01/2026-03-31", "el 31 de febrero": None, "la mesa": None,
}
PRUEBAS_HORA = [
    ("a las 5", "tutoría a las 5", "17:00"), ("a las 7", "", "19:00"), ("a las 8", "", "08:00"), ("a las 12", "", "12:00"),
    ("a las 9", "cena con Marta a las 9", "21:00"), ("a las 9", "El viernes ceno con Andrea a las 9", "21:00"),
    ("a las 9", "examen a las 9", "09:00"), ("a mediodía", "", "14:00"), ("a medianoche", "", "00:00"),
    ("a las 9 y media", "", "09:30"), ("a las 9 menos cuarto", "", "08:45"), ("a las cuatro menos cuarto", "", "15:45"),
    ("a la una menos cuarto", "", "12:45"), ("a las 5 y cuarto", "", "17:15"), ("a las 20:30", "", "20:30"),
    ("a las veinte treinta", "", "20:30"), ("a las 17h", "", "17:00"), ("a la una", "", "13:00"), ("a las diez y media", "", "10:30"),
    ("a las 8 de la mañana", "", "08:00"), ("a las 8 de la tarde", "", "20:00"), ("a las 11 de la noche", "", "23:00"),
    ("a las 12 de la noche", "", "00:00"), ("a las 12 de la mañana", "", "12:00"), ("a las 3 de la madrugada", "", "03:00"),
    ("a las 8", "mañana x la tarde a las 8 entreno", "20:00"), ("a las 7", "por la mañana a las 7 salgo", "07:00"),
    ("a las diez menos diez", "", "09:50"), ("de la biblioteca", "", None),
    ("a las 00:30", "", "00:30"), ("07:30", "", "07:30"), ("a las 7:30", "", "19:30"), ("a la 1 del mediodía", "", "13:00"),
    ("a las 3 del mediodía", "", "15:00"), ("a las 12 del mediodía", "", "12:00"),
]
PRUEBAS_ASIG = {"BBDD": "Bases de Datos", "bases de datos": "Bases de Datos", "pln": "PLN", "algebra": "Álgebra",
                "ESTADÍSTICA": "Estadística", "tfg": "TFG", "redes": "Redes", "redes sociales": None, "inglés": None}
PRUEBAS_PRIO = {"urgente": "alta", "es importante": "alta", "corre prisa": "alta", "lo antes posible": "alta",
                "sin prisa": "baja", "cuando puedas": "baja", "No es urgente": "baja", "no corre prisa": "baja", "mañana": None}


def pruebas():
    """Comprueba las convenciones. Devuelve la lista de fallos (vacía si todo va bien) y el total."""
    fallos, n = [], 0
    for casos, f in [(PRUEBAS_FECHA.items(), norm_fecha), (PRUEBAS_ASIG.items(), norm_asignatura), (PRUEBAS_PRIO.items(), norm_prioridad)]:
        for t, oro in casos:
            n += 1
            if f(t) != oro:
                fallos.append((f.__name__, t, oro, f(t)))
    for t, frase, oro in PRUEBAS_HORA:
        n += 1
        if norm_hora(t, frase) != oro:
            fallos.append(("norm_hora", t, oro, norm_hora(t, frase)))
    return fallos, n


if __name__ == "__main__":
    f, n = pruebas()
    print(f"{n - len(f)}/{n} pruebas correctas")
    for x in f:
        print("  FALLO", x)

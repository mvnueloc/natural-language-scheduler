"""Pruebas de regresión de los módulos (sin dependencias extra): python -m unittest discover tests

Los casos salen de las convenciones del enunciado y de formulaciones corrientes, no de la validación."""
import ast, json, os, tempfile, unicodedata, unittest

import tarea_a
import tarea_c
from normalizacion import norm_fecha, norm_hora, pruebas
from tarea_b import extraer_entidades, extraer_reglas, extraer_spacy
from utilidades import cargar, guardar, normalizar, sin_tildes


RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def funcion_del_notebook():
    """generar_predicciones tal como está en 3_evaluacion.ipynb (solo las definiciones: no ejecuta la comprobación final)."""
    with open(os.path.join(RAIZ, "3_evaluacion.ipynb"), encoding="utf-8") as f:
        celdas = ["".join(c["source"]) for c in json.load(f)["cells"] if c["cell_type"] == "code"]
    arbol = ast.parse(next(c for c in celdas if "def generar_predicciones" in c))
    arbol.body = [n for n in arbol.body if isinstance(n, (ast.Import, ast.FunctionDef))]
    espacio = {"cargar": cargar, "guardar": guardar}
    exec(compile(arbol, "3_evaluacion.ipynb", "exec"), espacio)
    return espacio["generar_predicciones"]


generar_predicciones = funcion_del_notebook()


def entidades(texto, *tipos):
    return [(e["tipo"], e["texto"], e.get("valor")) for e in extraer_reglas(texto) if not tipos or e["tipo"] in tipos]


class Convenciones(unittest.TestCase):
    def test_normalizacion(self):
        self.assertEqual(pruebas()[0], [])


class FechaYHora(unittest.TestCase):
    def comprobar(self, casos, *tipos):
        for texto, esperado in casos.items():
            with self.subTest(texto):
                self.assertEqual(entidades(texto, *tipos), esperado)

    def test_dia_de_la_semana_seguido_de_hora(self):
        self.comprobar({
            "Reunión el lunes 10:30": [("FECHA", "el lunes", "2026-02-16"), ("HORA", "10:30", "10:30")],
            "El jueves 17:00 dentista": [("FECHA", "El jueves", "2026-02-12"), ("HORA", "17:00", "17:00")],
            "Dentista el jueves 17.30": [("FECHA", "el jueves", "2026-02-12"), ("HORA", "17.30", "17:30")],
            "Dentista el jueves 17 h": [("FECHA", "el jueves", "2026-02-12"), ("HORA", "17 h", "17:00")],
            "Dentista el viernes 9h": [("FECHA", "el viernes", "2026-02-13"), ("HORA", "9h", "09:00")],
        })

    def test_dia_de_la_semana_seguido_de_cantidad(self):
        self.comprobar({
            "El miércoles una reunión con Elena": [("FECHA", "El miércoles", "2026-02-11")],
            "El jueves un examen": [("FECHA", "El jueves", "2026-02-12")],
            "El jueves dos reuniones": [("FECHA", "El jueves", "2026-02-12")],
            "El lunes 20 minutos de repaso": [("FECHA", "El lunes", "2026-02-16")],
            "el sábado 3 amigos vienen a cenar": [("FECHA", "el sábado", "2026-02-14")],
        }, "FECHA")

    def test_dia_de_la_semana_con_numero_de_dia(self):
        self.comprobar({
            "Dentista el martes 17": [("FECHA", "el martes 17", "2026-02-17")],
            "Reunión el viernes 13 a las 5": [("FECHA", "el viernes 13", "2026-02-13"), ("HORA", "a las 5", "17:00")],
            "El martes 17 reunión con el grupo": [("FECHA", "El martes 17", "2026-02-17")],
            "El martes diecisiete tengo examen": [("FECHA", "El martes diecisiete", "2026-02-17")],
            "El viernes 20 de febrero concierto": [("FECHA", "El viernes 20 de febrero", "2026-02-20")],
            "el martes 17, 10:30 examen": [("FECHA", "el martes 17", "2026-02-17"), ("HORA", "10:30", "10:30")],
        })

    def test_cambio_de_un_dia_a_otro(self):
        viernes_sabado = [("FECHA", "del viernes", "2026-02-13"), ("FECHA", "sábado", "2026-02-14")]
        self.comprobar({
            "Cambia la cena del viernes al sábado": viernes_sabado,
            "Pasa la reunión del viernes al sábado": viernes_sabado,
            "cámbiame la cena del viernes al sábado": viernes_sabado,
            "Muévelo del viernes al sábado": viernes_sabado,
            "Cambia la reunión del 16 al 20": [("FECHA", "del 16", "2026-02-16"), ("FECHA", "20", "2026-02-20")],
        })

    def test_intervalo_fuera_de_un_cambio(self):
        self.comprobar({
            "¿Qué tengo del viernes al sábado?": [("FECHA", "del viernes al sábado", "2026-02-13/2026-02-14")],
            "¿Qué tengo del 16 al 20?": [("FECHA", "del 16 al 20", "2026-02-16/2026-02-20")],
            "Enséñame lo que pasa del 16 al 20": [("FECHA", "del 16 al 20", "2026-02-16/2026-02-20")],
        })

    def test_horas_de_24(self):
        for trozo, hora in {"a las 00:30": "00:30", "a las 0:15": "00:15", "a las 00:00": "00:00", "07:30": "07:30",
                            "a las 05:00": "05:00", "a las 7:30": "19:30", "a las 5:00": "17:00", "a las 17:30": "17:30",
                            "a la 1 menos cuarto": "12:45", "a las 07:30 de la tarde": "19:30"}.items():
            with self.subTest(trozo):
                self.assertEqual(norm_hora(trozo), hora)

    def test_mediodia_con_numero(self):
        for trozo, hora in {"a la 1 del mediodía": "13:00", "a las 3 del mediodía": "15:00", "a las 2 del mediodía": "14:00",
                            "a la una y media del mediodía": "13:30", "a las 12 del mediodía": "12:00",
                            "a las 12 y media del mediodía": "12:30", "a mediodía": "14:00", "al mediodía": "14:00",
                            "a medio día": "14:00"}.items():
            with self.subTest(trozo):
                self.assertEqual(norm_hora(trozo), hora)

    def test_cantidades_que_no_son_horas(self):
        for texto in ["¿Cuál de las dos reuniones es antes?", "Entregar los ejercicios de los 3 temas", "a los 15 minutos salgo",
                      "Comprar regalos para las tres chicas", "Instalar Python versión 3.12", "El recibo son 12.50 euros",
                      "Pagar 12.50€ del recibo"]:
            with self.subTest(texto):
                self.assertEqual(entidades(texto, "HORA"), [])

    def test_horas_que_siguen_detectandose(self):
        self.comprobar({
            "¿Qué tengo a las 5 el jueves?": [("HORA", "a las 5", "17:00")],
            "Reunión a las 10 con Elena": [("HORA", "a las 10", "10:00")],
            "Clase de las 5": [("HORA", "de las 5", "17:00")],
            "quedo a las 8 en casa": [("HORA", "a las 8", "08:00")],
            "a las dos comida": [("HORA", "a las dos", "14:00")],
            "a las dos reunión con Elena": [("HORA", "a las dos", "14:00")],
            "a las 3 clase de PLN": [("HORA", "a las 3", "15:00")],
            "a ls 5 tngo clase": [("HORA", "a ls 5", "17:00")],
            "Reunión 10.30 con Elena": [("HORA", "10.30", "10:30")],
        }, "HORA")

    def test_aula_con_punto(self):
        self.comprobar({"Reunión en el aula 1.15": [("LUGAR", "aula 1.15", None)],
                        "Mañana a las 12.30 en el despacho 2.14": [("FECHA", "Mañana", "2026-02-10"),
                                                                    ("HORA", "a las 12.30", "12:30"),
                                                                    ("LUGAR", "despacho 2.14", None)]})


class Unicode(unittest.TestCase):
    TEXTO = "Mañana a las 5 reunión con Lucía el miércoles"

    def setUp(self):
        self.nfd = unicodedata.normalize("NFD", self.TEXTO)
        self.assertNotEqual(self.nfd, self.TEXTO)

    def test_mismas_entidades(self):
        self.assertEqual(extraer_reglas(self.nfd), extraer_reglas(self.TEXTO))
        self.assertEqual(extraer_spacy(self.nfd), extraer_spacy(self.TEXTO))
        self.assertEqual(extraer_entidades(self.nfd), extraer_entidades(self.TEXTO))

    def test_mismo_preprocesado(self):
        self.assertEqual(sin_tildes(unicodedata.normalize("NFD", "mañana")), "mañana")
        self.assertEqual(normalizar(self.nfd), normalizar(self.TEXTO))
        self.assertEqual(norm_fecha(unicodedata.normalize("NFD", "pasado mañana")), "2026-02-11")
        self.assertEqual(tarea_a.intencion_reglas(self.nfd), tarea_a.intencion_reglas(self.TEXTO))


class ReglasDeIntencion(unittest.TestCase):
    def test_enie(self):
        for texto, intencion in {"Añade pan a la lista": "crear_tarea", "añade dentista el jueves a las 5": "crear_evento",
                                 "Pasado mañana dentista a las 5": "crear_evento", "¿Qué tengo mañana?": "consultar",
                                 "Enséñame lo de mañana": "consultar"}.items():
            with self.subTest(texto):
                self.assertEqual(tarea_a.intencion_reglas(texto), intencion)

    def test_hora_con_letras(self):
        for texto in ["Comida con Marta a la una", "Comida con Marta a las dos", "Comida con Marta a la 1"]:
            with self.subTest(texto):
                self.assertTrue(tarea_a.R_HORA.search(tarea_a._preparar(texto)))

    def test_preparar_protege_pasado_manana(self):
        self.assertIn("PASADOMANANA", tarea_a._preparar("Cita pasado mañana"))
        self.assertTrue(tarea_a.R_CREAR.search(tarea_a._preparar("Añade pan")))
        self.assertTrue(tarea_a.R_FECHA.search(tarea_a._preparar("mañana comida")))


class AgendaPequena(unittest.TestCase):
    AGENDA = cargar("agenda.jsonl")
    RANKINGS = (tarea_c.ranking_claves, tarea_c.ranking_bm25, tarea_c.ranking_tfidf, tarea_c.ranking_estatico,
                tarea_c.ranking_frases, tarea_c.ranking_hibrido, tarea_c.ranking_agenda)

    def test_vacia(self):
        for f in self.RANKINGS:
            with self.subTest(f.__name__):
                self.assertEqual(f("borra lo del dentista", []), [])
        self.assertEqual(tarea_c.ranking_agenda("borra lo que tengo el jueves", []), [])
        self.assertEqual(tarea_c.puntuaciones_hibrido("borra lo del dentista", []), {})

    def test_una_entrada(self):
        for f in self.RANKINGS:
            with self.subTest(f.__name__):
                self.assertEqual(f("borra lo del dentista", self.AGENDA[6:7]), ["ag07"])

    def test_llm_con_menos_candidatas(self):
        import llm
        original = llm.generar
        self.addCleanup(setattr, llm, "generar", original)
        llm.generar = lambda mensajes, max_tokens=6: "5"
        ids, valida, _ = tarea_c.ranking_llm("borra el dentista", self.AGENDA[:3])
        self.assertEqual((sorted(ids), valida), (["ag01", "ag02", "ag03"], False))
        self.assertEqual(tarea_c.ranking_llm("borra el dentista", [])[:2], ([], False))


class GenerarPredicciones(unittest.TestCase):
    FRASES = [{"id": "te1", "texto": "El viernes ceno con Andrea a las 9"}, {"id": "te2", "texto": "Quita lo de la peluquería"},
              {"id": "te3", "texto": "¿Qué tiempo hace mañana?"}]

    def ejecutar(self, frases=None):
        with tempfile.TemporaryDirectory() as d:
            entrada, salida = os.path.join(d, "frases.jsonl"), os.path.join(d, "pred.jsonl")
            guardar(self.FRASES if frases is None else frases, entrada)
            preds = generar_predicciones(entrada, salida)
            self.assertEqual(json.loads(json.dumps(preds)), cargar(salida))
        return preds

    def romper(self, modulo, nombre, error=ValueError("roto")):
        def falla(*a, **k):
            raise error
        original = getattr(modulo, nombre)
        self.addCleanup(setattr, modulo, nombre, original)
        setattr(modulo, nombre, falla)

    def test_sin_etiquetas(self):
        p = self.ejecutar()
        self.assertEqual([x["intencion"] for x in p], ["crear_evento", "borrar", "otro"])
        self.assertEqual([len(x["ref_ranking"]) for x in p], [30, 30, 30])
        self.assertEqual(p[2]["entidades"], [])
        self.assertEqual(self.ejecutar([]), [])

    def test_un_fallo_no_afecta_a_las_otras_tareas(self):
        import tarea_b
        self.romper(tarea_b, "extraer_entidades")
        with self.assertWarns(UserWarning):
            p = self.ejecutar()
        self.assertEqual([x["entidades"] for x in p], [[], [], []])
        self.assertEqual([x["intencion"] for x in p], ["crear_evento", "borrar", "otro"])
        self.assertEqual(p[1]["ref_ranking"][0], "ag21")

    def test_respaldo_de_la_intencion(self):
        tarea_a.predecir_intencion("hola")                                  # carga el híbrido
        a3 = tarea_a._modelo.named_estimators_["A3"]
        textos = [x["texto"] for x in cargar("mi_train.jsonl")[:40]]
        esperado = [str(tarea_a._modelo.classes_[i]) for i in a3.predict(textos)]
        self.romper(tarea_a, "codificar", OSError("sin conexión"))
        with self.assertWarns(UserWarning):
            self.assertEqual([tarea_a.predecir_intencion(t) for t in textos], esperado)

    def test_fallo_de_la_intencion(self):
        self.romper(tarea_a, "predecir_intencion")
        with self.assertWarns(UserWarning):
            p = self.ejecutar()
        self.assertEqual({x["intencion"] for x in p}, {"otro"})
        self.assertTrue(p[0]["entidades"])              # sin intención fiable no se aplica el filtro «otro»

    def test_sin_minilm_usa_bm25(self):
        self.romper(tarea_a, "codificar", OSError("sin conexión"))
        with self.assertWarns(UserWarning):
            p = self.ejecutar()
        self.assertEqual([x["intencion"] for x in p], ["crear_evento", "borrar", "otro"])    # A sigue con A3
        self.assertEqual(p[1]["ref_ranking"], tarea_c.ranking_bm25(self.FRASES[1]["texto"], cargar("agenda.jsonl")))


if __name__ == "__main__":
    unittest.main()

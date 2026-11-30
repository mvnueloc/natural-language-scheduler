# natural-language-scheduler

Asistente de agenda en lenguaje natural — práctica final de PLN 2026/27. El plan de trabajo por fases está en [PLAN.md](PLAN.md).

## Requisitos

- Un equipo compatible: Mac con Apple Silicon (macOS 14 o posterior), Windows o Linux x86-64. Los Mac con Intel no sirven. Solo se ha probado en un Mac M2 de 8 GB.
- ~6 GB libres en disco (más si se instala PyTorch con CUDA) y 8 GB de RAM como mínimo.
- [Git](https://git-scm.com/) y [uv](https://docs.astral.sh/uv/getting-started/installation/). No hace falta instalar Python: uv descarga la versión 3.12.

## Instalación

Los comandos se ejecutan en orden y son iguales en todos los sistemas, salvo donde se indica.

### 1. Instalar uv y clonar el repositorio

macOS o Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Abrir una terminal nueva y clonar:

```bash
git clone https://github.com/mvnueloc/natural-language-scheduler.git
```

```bash
cd natural-language-scheduler
```

### 2. Crear y activar el entorno

```bash
uv venv --python 3.12 --managed-python .venv
```

macOS o Linux:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Si PowerShell bloquea la activación, ejecutar `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned` y repetirla.

El entorno tiene que estar activado en todos los pasos siguientes.

### 3. Instalar las dependencias

```bash
uv pip install -r requirements.txt
```

### 4. Ajustar PyTorch (solo algunos equipos)

| Equipo | Qué hacer |
|---|---|
| Mac con Apple Silicon | Nada (usa la GPU por MPS) |
| Linux con GPU NVIDIA | Nada (usa CUDA) |
| Windows sin GPU NVIDIA | Nada (usa la CPU) |
| Windows con GPU NVIDIA | Instalar la versión con CUDA |
| Linux sin GPU NVIDIA | Opcional: instalar la versión de CPU, que ocupa menos |

Windows con GPU NVIDIA. La «CUDA Version» que muestra `nvidia-smi` debe ser 13.2 o posterior (si no, actualizar el controlador). No hace falta instalar CUDA Toolkit.

```bash
uv pip install "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
```

Linux sin GPU NVIDIA:

```bash
uv pip install "torch==2.15.0+cpu" --index-url https://download.pytorch.org/whl/cpu
```

### 5. Instalar el modelo de spaCy

```bash
uv pip install https://github.com/explosion/spacy-models/releases/download/es_core_news_md-3.8.0/es_core_news_md-3.8.0-py3-none-any.whl
```

(`python -m spacy download` no funciona porque un entorno de uv no incluye `pip`.)

### 6. Registrar el kernel de Jupyter

```bash
python -m ipykernel install --user --name pln-agenda --display-name "PLN agenda (.venv)"
```

## Modelos de Hugging Face

| Modelo | Para qué | Tamaño |
|---|---|---|
| [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | LLM local (`llm.py`) | ≈ 3 GB |
| [`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) | Embeddings de frase | ≈ 0,5 GB |
| [`dccuchile/bert-base-spanish-wwm-cased`](https://huggingface.co/dccuchile/bert-base-spanish-wwm-cased) (BETO) | Vectores de subpalabra (B3) | ≈ 0,45 GB |

No hace falta cuenta ni token. Se descargan solos la primera vez que se usan, pero conviene bajarlos antes.

### Descargar

Desde la carpeta del proyecto:

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct
```

MiniLM se descarga cargándolo desde el código, para bajar solo los archivos que se usan:

```bash
python -c "import tarea_a; tarea_a._sentence_transformer(); print('MiniLM listo')"
```

BETO, igual (solo hace falta para ejecutar `2B`):

```bash
python -c "import tarea_b; tarea_b._cargar_beto(); print('BETO listo')"
```

### Comprobar

```bash
python -c "import llm; llm.cargar_modelo(); print('LLM cargado en', llm._dispositivo)"
```

Debe terminar con `LLM cargado en mps`, `cuda` o `cpu`. El dispositivo se elige automáticamente. En CPU funciona, pero es más lento y necesita unos 6 GB de RAM libres solo para el modelo.

### Carpeta de descarga y uso sin Internet

Los modelos se guardan en `~/.cache/huggingface/hub` (Windows: `C:\Users\<usuario>\.cache\huggingface\hub`).

| Para | macOS / Linux | Windows (PowerShell) |
|---|---|---|
| Usar otra carpeta | `export HF_HOME=/ruta/modelos` | `$env:HF_HOME = "D:\modelos"` |
| Trabajar sin Internet (ya descargados) | `export HF_HUB_OFFLINE=1` | `$env:HF_HUB_OFFLINE = "1"` |

Estas variables solo valen para la terminal actual: definirlas antes de descargar y antes de abrir Jupyter.

## Ejecución

```bash
jupyter lab
```

En cada notebook, elegir el kernel **PLN agenda (.venv)** y ejecutar en este orden:

1. `1_corpus.ipynb`: genera `mi_train.jsonl` y `mi_validacion.jsonl` (una sola vez; ya están en el repositorio)
2. `2A_intencion.ipynb`, `2B_extraccion.ipynb`, `2C_consulta.ipynb`: generan `resultados/resultados_*.json` y `tarea_*.py`
3. `3_evaluacion.ipynb`: tabla comparativa, experimentos E1–E4 y `generar_predicciones`
4. `4_asistente.ipynb`: asistente y celda de demostración

La primera ejecución de `2A` tarda unos 45 minutos en un Mac M2 de 8 GB. La primera de `2B` y `2C` depende también del LLM; con sus respuestas ya guardadas, tardan unos 3 y 2 minutos. `3` tarda menos de un minuto. Las respuestas del LLM se guardan en `cache_llm/` (no está en git) y se reutilizan en las siguientes.

`4` tarda unos 20 segundos y no usa el LLM. Para conversar con el asistente, poner `INTERACTIVO = True` en su celda.

Para pasar las pruebas (incluidos los 14 casos de la demo):

```bash
python -m unittest discover tests
```

Para evaluar unas predicciones desde la terminal:

```bash
python evaluar.py mi_validacion.jsonl pred_validacion.jsonl
```

## Problemas frecuentes

| Síntoma | Qué hacer |
|---|---|
| Windows con NVIDIA, pero el LLM carga en `cpu` | Repetir el paso 4 y comprobar el controlador con `nvidia-smi` |
| Falta de memoria al cargar el LLM | Cerrar otros programas y notebooks |
| `CUDA out of memory` | Forzar la CPU antes de ejecutar: `export CUDA_VISIBLE_DEVICES=-1` (PowerShell: `$env:CUDA_VISIBLE_DEVICES = "-1"`) |
| Aviso de *symlinks* en Windows al descargar | Se puede ignorar |

## Estructura

| Ruta | Contenido |
|---|---|
| `train.jsonl`, `agenda.jsonl`, `evaluar.py` | Datos y script de evaluación oficiales (no modificar) |
| `plantillas/` | Plantillas originales del profesor (no modificar) |
| `1_corpus.ipynb` … `4_asistente.ipynb` | Notebooks de trabajo (copias de las plantillas) |
| `utilidades.py` | Funciones comunes (carga, guardado, anotación, preprocesado) |
| `tarea_a.py`, `tarea_b.py`, `tarea_c.py` | Enfoques elegidos, exportados para el asistente y `generar_predicciones` |
| `normalizacion.py` | Valores de fecha, hora, asignatura y prioridad (`python normalizacion.py` ejecuta sus pruebas) |
| `llm.py` | Carga única del LLM local y caché de respuestas |
| `datos/` | Frases propias y errores anotados de E4 (`errores_e4.csv`) |
| `tests/` | Pruebas de regresión y del asistente |
| `modelos/` | Modelos entrenados y embeddings cacheados |
| `resultados/` | `resultados_*.json` y figuras para la memoria |
| `memoria/` | Fuente de la memoria |
| `requirements.in`, `requirements.txt` | Dependencias directas y versiones fijadas (se regeneran con `uv pip compile requirements.in -o requirements.txt`) |

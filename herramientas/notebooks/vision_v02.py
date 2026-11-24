"""Genera entrenamiento_vision/notebook.ipynb: versión de Colab de V-02 (transfer learning de expresiones faciales).

Autocontenido (no importa del repositorio): en Colab basta con subir el notebook; los datos se descargan de Kaggle
(FER-2013, solo desarrollo) o se suben como `vision_propio.zip` (conjunto propio, V-01). Reproduce `train.py` con los
mismos hiperparámetros; `entrenamiento_vision/test_notebook.py` vigila que coincidan.

Uso (necesita torch, nbclient e ipykernel; FER-2013 en entrenamiento_vision/datos/desarrollo/fer2013):
    venv-vision/bin/python herramientas/notebooks/vision_v02.py
"""
import tempfile
from pathlib import Path

import nbformat
from nb import Cuaderno
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parents[2]
DESTINO = RAIZ / "entrenamiento_vision" / "notebook.ipynb"
FER_LOCAL = RAIZ / "entrenamiento_vision" / "datos" / "desarrollo" / "fer2013"

CABECERA = """# <center>**Tecnológico de Costa Rica**</center>

***IC-6200 / Inteligencia artificial***

Profesor

*   **Efren Jimenez Delgado**

Proyecto JarvisTEC, II Semestre 2026 (Etapa 2: aplicación multimodal con deep learning)"""

c = Cuaderno()
c.celdas[0] = nbformat.v4.new_markdown_cell(CABECERA)
c.portada(
    problema="""En la primera etapa, JarvisTEC reconocía la emoción del usuario con servicios externos (Azure Face y Gemini). La segunda etapa pide reemplazarlos por **modelos propios** entrenados con *transfer learning* y compararlos con la misma partición de datos.

La tarea es una **clasificación de imágenes en 4 clases**: `felicidad`, `tristeza`, `sorpresa` y `neutral`. Con pocas imágenes propias (unas 300) no es posible entrenar una red desde cero; en cambio, una red preentrenada en ImageNet ya sabe extraer bordes, texturas y formas, y solo hay que adaptar sus últimas capas a las expresiones.""",
    titulo="Caso Aplicado: Expresiones Faciales con Transfer Learning",
    subtitulo="MobileNetV3 y EfficientNet-B0 ajustadas en dos fases",
    temas="Transfer learning · Fine-tuning por fases · Aumento de datos · BatchNorm · Fuga de información por persona",
    herramientas="Python · PyTorch · Torchvision · Scikit-learn · Matplotlib",
    hilo=[("1 — Entendimiento", "¿Qué imágenes hay, de qué clases y cómo están particionadas?"),
          ("2 — Exploración", "¿Están balanceadas las clases y cómo se ven las imágenes?"),
          ("3 — Modelo", "¿Cómo se adapta una red preentrenada sin destruir lo que ya sabe?"),
          ("4 — Evaluación", "¿Qué tan bien clasifica cada arquitectura cada clase y cuánto tarda?")],
    nota="con la fuente `fer2013` el notebook usa un conjunto público **solo para desarrollar el pipeline**: no tiene identificador de persona y sus cifras no van al artículo. Las cifras del artículo salen de la fuente `propio` **entrenada con `train.py`**: este notebook no guarda `modelo.pt` ni el `metricas.json` con las predicciones que necesitan `exportar.py` y `comparar.py`. En Colab con GPU: `!git clone <repositorio> && cd jarvis-tec && pip install -r entrenamiento_vision/requirements.txt`, subir los recortes a `entrenamiento_vision/datos/` y correr `!python entrenamiento_vision/train.py --fuente propio --arquitectura mobilenet_v3 --por-persona` (y lo mismo con `efficientnet_b0`).",
    introduccion="Este notebook es la versión de Colab de la tarea V-02 del proyecto: reproduce de forma didáctica `entrenamiento_vision/train.py` con los mismos hiperparámetros. Las salidas guardadas se generaron en CPU con un subconjunto pequeño de FER-2013; en Colab con GPU se pueden usar más imágenes y épocas.")

c.md("### Librerías")
c.code("""# Pillow 13.0.0, como la app: otra versión cambia el redimensionado y las cifras no serían las de la demo.
import PIL
if PIL.__version__ != "13.0.0":
    %pip install -q pillow==13.0.0
    raise SystemExit("Se instaló Pillow 13.0.0: reinicie el entorno de ejecución y vuelva a ejecutar el notebook.")
# Manejo de datos y gráficos
import os, random, time, copy, zipfile, statistics
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
%matplotlib inline
from PIL import Image
# Deep learning
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T
# Métricas
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
# Ignorar Warnings
import warnings
warnings.filterwarnings('ignore')

SEMILLA = 42
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"
print("Dispositivo:", DISPOSITIVO, "| torch", torch.__version__)""")

c.md("""### Parámetros

- `FUENTE`: `"fer2013"` (desarrollo, se descarga de Kaggle) o `"propio"` (conjunto del equipo, subir `vision_propio.zip` con `manifiesto.csv`, `recortes.csv` y `recortes/`: los rostros ya recortados con `recortar.py`, igual que hace la app con YuNet).
- Los hiperparámetros de las dos fases son los de `train.py`. En CPU se usan menos imágenes y épocas para que el notebook termine en minutos.""")
c.code("""FUENTE = "fer2013"   # "fer2013" o "propio"
CLASES = ["felicidad", "tristeza", "sorpresa", "neutral"]
ARQUITECTURAS = ["mobilenet_v3", "efficientnet_b0"]

# Hiperparámetros de train.py (Config)
TAMANO, LOTE = 224, 32
LR_CABEZA, LR_AJUSTE = 1e-3, 1e-4
BLOQUES_AJUSTE, PACIENCIA = 3, 3
# Épocas e imágenes: completas en GPU, reducidas en CPU
EN_GPU = DISPOSITIVO == "cuda"
EPOCAS_CABEZA, EPOCAS_AJUSTE = (3, 6) if EN_GPU else (2, 2)
POR_CLASE, POR_CLASE_PRUEBA = (1000, 500) if EN_GPU else (200, 100)   # solo FER-2013
print(f"Épocas: {EPOCAS_CABEZA} + {EPOCAS_AJUSTE} | imágenes por clase (FER-2013): {POR_CLASE} entrenamiento+validación, {POR_CLASE_PRUEBA} prueba")""")

c.md("""---
# Sección 1: Entendimiento de los Datos
---

## Entendimiento de los Datos

**FER-2013** (Goodfellow et al., 2013) reúne caras de 48x48 píxeles en escala de grises en 7 clases. Se usan 4, con este mapeo: `happy` a felicidad, `sad` a tristeza, `surprise` a sorpresa y `neutral` a neutral. Trae una carpeta `train/` y otra `test/`. Como no dice qué persona aparece en cada imagen, `train/` se divide al azar (estratificado) en entrenamiento y validación, y `test/` es la prueba.

El **conjunto propio** (V-01) trae un `manifiesto.csv` con la ruta, la persona, la clase y la partición de cada imagen. La partición es **por persona**: nadie aparece en dos particiones, lo que evita que el modelo se evalúe con caras que ya vio.

En Colab, FER-2013 se descarga con `kagglehub` (ya instalado); si no hay conexión con Kaggle, la celda pide subir `fer2013.zip`.""")
c.code("""# Ubicar los datos (sample_data/, carpeta actual, Kaggle o subida manual)
MAPEO_FER = {"happy": "felicidad", "sad": "tristeza", "surprise": "sorpresa", "neutral": "neutral"}

def pedir_archivo(nombre):
    from google.colab import files
    print("Seleccione el archivo", nombre)
    return next(iter(files.upload()))

def ubicar_fer2013():
    for candidato in ("sample_data/fer2013", "fer2013"):
        if os.path.isdir(os.path.join(candidato, "train")):
            return Path(candidato)
    try:
        import kagglehub
        return Path(kagglehub.dataset_download("msambare/fer2013"))
    except Exception as error:
        print("No se pudo descargar de Kaggle:", error)
    with zipfile.ZipFile(pedir_archivo("fer2013.zip")) as comprimido:
        comprimido.extractall("fer2013")
    return Path("fer2013")

def ubicar_propio():
    for candidato in ("sample_data/vision_propio", "vision_propio"):
        if os.path.isfile(os.path.join(candidato, "manifiesto.csv")):
            return Path(candidato)
    with zipfile.ZipFile(pedir_archivo("vision_propio.zip")) as comprimido:
        comprimido.extractall("vision_propio")
    return Path("vision_propio")

RAIZ_DATOS = ubicar_fer2013() if FUENTE == "fer2013" else ubicar_propio()
print("Datos:", RAIZ_DATOS)""")
c.code("""# Lista de muestras (ruta, clase, partición, persona) con la partición ya fijada
def imagenes(carpeta):
    return sorted(p for p in Path(carpeta).glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

def muestras_fer2013(raiz, por_clase, por_clase_prueba, proporcion_validacion=0.15):
    azar = random.Random(SEMILLA)
    muestras = []
    for carpeta, clase in MAPEO_FER.items():
        entrenamiento = imagenes(raiz / "train" / carpeta)
        azar.shuffle(entrenamiento)
        entrenamiento = entrenamiento[:por_clase]
        corte = round(len(entrenamiento) * proporcion_validacion)
        muestras += [(r, clase, "validacion", None) for r in entrenamiento[:corte]]
        muestras += [(r, clase, "entrenamiento", None) for r in entrenamiento[corte:]]
        prueba = imagenes(raiz / "test" / carpeta)
        azar.shuffle(prueba)
        muestras += [(r, clase, "prueba", None) for r in prueba[:por_clase_prueba]]
    return muestras

# Lo mismo que particionar.verificar (SPEC de V-01): sin fuga por persona ni por hash, mínimo de imágenes y todas las
# clases en cada partición. Se aplica antes y después de descartar las fotos sin rostro.
def verificar(filas, minimo=200):
    errores = []
    for clave in ("persona", "sha256"):
        partes = {}
        for fila in filas:
            partes.setdefault(fila[clave], set()).add(fila["particion"])
        errores += [f"Fuga: {clave} {valor[:12]} en {sorted(p)}" for valor, p in partes.items() if len(p) > 1]
    if len(filas) < minimo:
        errores.append(f"Hay {len(filas)} imágenes; el mínimo es {minimo}.")
    presentes = {(fila["particion"], fila["clase"]) for fila in filas}
    errores += [f"La partición '{p}' no tiene imágenes de '{c}'."
                for p in ("entrenamiento", "validacion", "prueba") for c in CLASES if (p, c) not in presentes]
    return errores

def muestras_propio(raiz):
    import csv
    with open(raiz / "manifiesto.csv", newline="", encoding="utf-8") as archivo:
        filas = list(csv.DictReader(archivo))
    errores = verificar(filas)
    assert not errores, "El manifiesto no cumple el SPEC: " + "; ".join(errores)
    # La app clasifica el rostro recortado (YuNet + margen), no la foto entera: se entrena con los recortes de
    # recortar.py. Las fotos sin rostro (recorte vacío) se descartan, como en datos.desde_manifiesto.
    with open(raiz / "recortes.csv", newline="", encoding="utf-8") as archivo:
        recortes = {f["ruta"]: f for f in csv.DictReader(archivo)}
    desactualizadas = [f["ruta"] for f in filas if recortes.get(f["ruta"], {}).get("sha256") != f["sha256"]]
    assert not desactualizadas, f"Recortes desactualizados: volver a correr recortar.py ({desactualizadas[:3]})"
    # La huella del recorte (recorte.py, YuNet y margen) no se comprueba aquí, porque el notebook no tiene recorte.py:
    # armar el zip justo después de correr recortar.py.
    quedan = [f for f in filas if recortes[f["ruta"]]["recorte"]]
    errores = verificar(quedan)
    assert not errores, "Sin las fotos sin rostro, el conjunto no cumple el SPEC: " + "; ".join(errores)
    return [(raiz / "recortes" / recortes[f["ruta"]]["recorte"], f["clase"], f["particion"], f["persona"]) for f in quedan]

MUESTRAS = muestras_fer2013(RAIZ_DATOS, POR_CLASE, POR_CLASE_PRUEBA) if FUENTE == "fer2013" else muestras_propio(RAIZ_DATOS)
PARTICIONES = ["entrenamiento", "validacion", "prueba"]
GRUPOS = {p: [m for m in MUESTRAS if m[2] == p] for p in PARTICIONES}
print(len(MUESTRAS), "imágenes")""")

c.md("""---
# Sección 2: Exploración
---

## Exploración

Se revisa cuántas imágenes hay por clase y partición (un desbalance fuerte haría engañosa la exactitud) y cómo se ven algunas.""")
c.code("""# Imágenes por clase y partición
print(f"{'clase':<12}" + "".join(f"{p:>15}" for p in PARTICIONES))
for clase in CLASES:
    print(f"{clase:<12}" + "".join(f"{sum(1 for m in GRUPOS[p] if m[1] == clase):>15}" for p in PARTICIONES))

figura, eje = plt.subplots(figsize=(7, 3))
ancho = 0.25
for i, particion in enumerate(PARTICIONES):
    eje.bar(np.arange(len(CLASES)) + i * ancho, [sum(1 for m in GRUPOS[particion] if m[1] == c) for c in CLASES], ancho, label=particion)
eje.set_xticks(np.arange(len(CLASES)) + ancho, CLASES)
eje.set_ylabel("imágenes")
eje.set_title("Imágenes por clase y partición")
eje.legend()
plt.tight_layout()
plt.show()""")
c.code("""# Ejemplos por clase (entrenamiento)
figura, ejes = plt.subplots(len(CLASES), 6, figsize=(9, 6.5))
for fila, clase in enumerate(CLASES):
    ejemplos = [m for m in GRUPOS["entrenamiento"] if m[1] == clase][:6]
    for columna, muestra in enumerate(ejemplos):
        ejes[fila, columna].imshow(Image.open(muestra[0]).convert("RGB"))
        ejes[fila, columna].axis("off")
    ejes[fila, 0].set_title(clase, loc="left", fontsize=9)
plt.tight_layout()
plt.show()
with Image.open(MUESTRAS[0][0]) as ejemplo:
    print("Tamaño y modo de una imagen:", ejemplo.size, ejemplo.mode)""")
c.md("""Las imágenes de FER-2013 son pequeñas y en gris; las redes preentrenadas esperan 224x224 en color, así que se convierten a RGB (repitiendo el canal) y se escalan. Se normalizan con la media y la desviación de ImageNet, las mismas con las que se entrenaron los pesos.

**Aumento de datos** (solo en entrenamiento), para que la emoción se reconozca en cualquier versión de la imagen: recorte aleatorio entre 70 y 100 % del área (rostro más cerca o más lejos), espejo horizontal (una expresión no cambia al reflejarla), desplazamiento de hasta 10 %, rotación de hasta 15 grados, inclinación y perspectiva leves (cabeza girada), cambios de brillo, contraste, saturación y tono, a veces en gris o desenfocada (la webcam varía) y, a veces, un trozo pequeño tapado (mano o lentes). Los rangos son moderados: más fuertes cortarían la boca o las cejas.

**Predicción con vistas (TTA):** al evaluar, cada imagen se clasifica dos veces, tal cual y reflejada, y se promedian las probabilidades. La aplicación hace lo mismo (`tta` en `preproceso.json`).""")
c.code("""# Transformaciones y conjuntos de datos
MEDIA, DESVIACION = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

def transformaciones(entrenamiento):
    if entrenamiento:
        pasos = [T.RandomResizedCrop(TAMANO, scale=(0.7, 1.0), ratio=(0.85, 1.15)), T.RandomHorizontalFlip(),
                 T.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=5),
                 T.RandomPerspective(distortion_scale=0.15, p=0.2),
                 T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03), T.RandomGrayscale(0.1),
                 T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2)]
        finales = [T.RandomErasing(p=0.25, scale=(0.02, 0.1), value=0)]
    else:
        pasos, finales = [T.Resize((TAMANO, TAMANO))], []
    return T.Compose([*pasos, T.ToTensor(), T.Normalize(MEDIA, DESVIACION), *finales])

class Conjunto(Dataset):
    def __init__(self, muestras, entrenamiento):
        self.muestras, self.transformacion = muestras, transformaciones(entrenamiento)
    def __len__(self):
        return len(self.muestras)
    def __getitem__(self, i):
        ruta, clase, _, _ = self.muestras[i]
        with Image.open(ruta) as imagen:
            return self.transformacion(imagen.convert("RGB")), CLASES.index(clase)

def cargador(muestras, entrenamiento):
    return DataLoader(Conjunto(muestras, entrenamiento), batch_size=LOTE, shuffle=entrenamiento,
                      generator=torch.Generator().manual_seed(SEMILLA), num_workers=0)""")

c.md("""---
# Sección 3: Ajuste del Modelo
---

## Ajuste del Modelo

Se comparan dos arquitecturas preentrenadas en ImageNet, distintas en tamaño y costo: **MobileNetV3-Large** (Howard et al., 2019), pensada para dispositivos móviles, y **EfficientNet-B0** (Tan y Le, 2019), que escala de forma balanceada la profundidad, el ancho y la resolución. A las dos se les reemplaza la última capa por una de 4 salidas.

El ajuste es en **dos fases**:

1. **Cabeza:** la base (`features`) queda congelada y solo se entrena la capa nueva, con tasa 1e-3. Mientras la capa nueva es aleatoria, sus gradientes son grandes y podrían dañar las características preentrenadas.
2. **Ajuste:** se descongelan los últimos 3 bloques de la base (los más específicos) con una tasa 10 veces menor (1e-4). Se detiene si el F1 macro de validación no mejora en 3 épocas.

**Detalle importante:** congelar los pesos no congela las **BatchNorm**, que en modo entrenamiento siguen actualizando sus estadísticas con los datos nuevos. Con imágenes tan distintas a ImageNet eso degradó la validación en la fase de cabeza (en las pruebas del proyecto, el F1 de MobileNetV3 tras la primera época pasó de 0.14 a 0.40 al corregirlo). Por eso las BatchNorm congeladas se dejan en modo evaluación.

La época se elige **solo con validación** (mayor F1 macro); la prueba se usa una sola vez al final.""")
c.code("""# Modelos, congelado por fases y BatchNorm congeladas
FABRICAS = {
    "mobilenet_v3": ("MobileNetV3-Large", models.mobilenet_v3_large, models.MobileNet_V3_Large_Weights.IMAGENET1K_V2),
    "efficientnet_b0": ("EfficientNet-B0", models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}

def construir(arquitectura):
    _, fabrica, pesos = FABRICAS[arquitectura]
    modelo = fabrica(weights=pesos)
    modelo.classifier[-1] = nn.Linear(modelo.classifier[-1].in_features, len(CLASES))
    return modelo.to(DISPOSITIVO)

def congelar_base(modelo):
    for p in modelo.features.parameters():
        p.requires_grad = False
    for p in modelo.classifier.parameters():
        p.requires_grad = True

def descongelar_ultimos(modelo, bloques):
    congelar_base(modelo)
    for bloque in list(modelo.features.children())[-bloques:]:
        for p in bloque.parameters():
            p.requires_grad = True

def modo_entrenamiento(modelo):
    modelo.train()
    for modulo in modelo.modules():
        if isinstance(modulo, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in modulo.parameters()):
            modulo.eval()""")
c.code("""# Evaluación y entrenamiento en dos fases
def predecir(modelo, muestras):
    modelo.eval()
    reales, predichas = [], []
    with torch.no_grad():
        for imagenes, etiquetas in cargador(muestras, entrenamiento=False):
            imagenes = imagenes.to(DISPOSITIVO)
            probabilidades = (modelo(imagenes).softmax(1) + modelo(torch.flip(imagenes, dims=[3])).softmax(1)) / 2  # TTA
            predichas.append(probabilidades.argmax(1).cpu().numpy())
            reales.append(etiquetas.numpy())
    return np.concatenate(reales), np.concatenate(predichas)

def metricas(reales, predichas):
    etiquetas = list(range(len(CLASES)))
    precision, recall, f1, soporte = precision_recall_fscore_support(reales, predichas, labels=etiquetas, zero_division=0)
    return {"accuracy": accuracy_score(reales, predichas),
            "f1_macro": f1_score(reales, predichas, labels=etiquetas, average="macro", zero_division=0),
            "por_clase": {c: (precision[i], recall[i], f1[i], int(soporte[i])) for i, c in enumerate(CLASES)},
            "matriz": confusion_matrix(reales, predichas, labels=etiquetas)}

def entrenar(arquitectura):
    random.seed(SEMILLA); np.random.seed(SEMILLA); torch.manual_seed(SEMILLA)
    modelo = construir(arquitectura)
    perdida = nn.CrossEntropyLoss()
    datos_entrenamiento = cargador(GRUPOS["entrenamiento"], entrenamiento=True)
    historial, mejor, mejores_pesos = [], None, None
    for fase, epocas, tasa in (("cabeza", EPOCAS_CABEZA, LR_CABEZA), ("ajuste", EPOCAS_AJUSTE, LR_AJUSTE)):
        if fase == "cabeza":
            congelar_base(modelo)
        else:
            descongelar_ultimos(modelo, BLOQUES_AJUSTE)
        optimizador = torch.optim.AdamW([p for p in modelo.parameters() if p.requires_grad], lr=tasa)
        sin_mejora = 0
        for epoca in range(1, epocas + 1):
            modo_entrenamiento(modelo)
            total = 0.0
            for imagenes, etiquetas in datos_entrenamiento:
                imagenes, etiquetas = imagenes.to(DISPOSITIVO), etiquetas.to(DISPOSITIVO)
                optimizador.zero_grad()
                valor = perdida(modelo(imagenes), etiquetas)
                valor.backward()
                optimizador.step()
                total += valor.item() * len(etiquetas)
            validacion = metricas(*predecir(modelo, GRUPOS["validacion"]))
            registro = {"fase": fase, "epoca": epoca, "perdida": total / len(GRUPOS["entrenamiento"]), "val_f1": validacion["f1_macro"]}
            historial.append(registro)
            print(f"{arquitectura:<16} {fase:<7} época {epoca}: pérdida {registro['perdida']:.4f} · F1 macro validación {registro['val_f1']:.4f}")
            if mejor is None or registro["val_f1"] > mejor["val_f1"]:
                mejor, mejores_pesos, sin_mejora = registro, copy.deepcopy(modelo.state_dict()), 0
            else:
                sin_mejora += 1
            if fase == "ajuste" and sin_mejora >= PACIENCIA:
                break
    modelo.load_state_dict(mejores_pesos)
    return modelo, historial, mejor""")
c.code("""# Entrenar las dos arquitecturas con la misma partición y la misma semilla
RESULTADOS = {}
for arquitectura in ARQUITECTURAS:
    inicio = time.perf_counter()
    modelo, historial, mejor = entrenar(arquitectura)
    RESULTADOS[arquitectura] = {"modelo": modelo, "historial": historial, "mejor": mejor,
                                "minutos": (time.perf_counter() - inicio) / 60}
    print(f"-> mejor época: {mejor['fase']} {mejor['epoca']} (F1 macro validación {mejor['val_f1']:.4f}), {RESULTADOS[arquitectura]['minutos']:.1f} min\\n")""")
c.code("""# Curvas de entrenamiento (la línea punteada separa la fase de cabeza de la de ajuste)
figura, (eje_perdida, eje_f1) = plt.subplots(1, 2, figsize=(10, 3.5))
for arquitectura, resultado in RESULTADOS.items():
    eje_perdida.plot([r["perdida"] for r in resultado["historial"]], marker="o", label=FABRICAS[arquitectura][0])
    eje_f1.plot([r["val_f1"] for r in resultado["historial"]], marker="o", label=FABRICAS[arquitectura][0])
for eje, titulo in ((eje_perdida, "Pérdida de entrenamiento"), (eje_f1, "F1 macro de validación")):
    eje.axvline(EPOCAS_CABEZA - 0.5, color="gray", linestyle="--", linewidth=0.8)
    eje.set(title=titulo, xlabel="época")
    eje.legend()
plt.tight_layout()
plt.show()""")

c.md("""---
# Sección 4: Evaluación
---

## Evaluación en la partición de prueba

Cada modelo se evalúa **una sola vez** en la prueba, con los pesos de su mejor época de validación. Se reportan la exactitud, el F1 macro (promedio sin ponderar entre clases, útil si hay desbalance), la precisión, la exhaustividad y el F1 por clase, la matriz de confusión y el tiempo de inferencia por imagen.""")
c.code("""# Métricas de prueba por clase
for arquitectura, resultado in RESULTADOS.items():
    prueba = metricas(*predecir(resultado["modelo"], GRUPOS["prueba"]))
    resultado["prueba"] = prueba
    print(f"{FABRICAS[arquitectura][0]}: exactitud {prueba['accuracy']:.4f} · F1 macro {prueba['f1_macro']:.4f}")
    print(f"  {'clase':<12}{'precisión':>10}{'recall':>10}{'F1':>10}{'soporte':>10}")
    for clase, (p, r, f, s) in prueba["por_clase"].items():
        print(f"  {clase:<12}{p:>10.3f}{r:>10.3f}{f:>10.3f}{s:>10}")
    print()""")
c.code("""# Matrices de confusión (filas: clase real; columnas: clase predicha)
figura, ejes = plt.subplots(1, len(RESULTADOS), figsize=(5 * len(RESULTADOS), 4))
for eje, (arquitectura, resultado) in zip(np.atleast_1d(ejes), RESULTADOS.items()):
    matriz = resultado["prueba"]["matriz"]
    eje.imshow(matriz, cmap="Blues")
    eje.set(xticks=range(len(CLASES)), yticks=range(len(CLASES)), xlabel="predicha", ylabel="real", title=FABRICAS[arquitectura][0])
    eje.set_xticklabels(CLASES, rotation=45, ha="right")
    eje.set_yticklabels(CLASES)
    for i in range(len(CLASES)):
        for j in range(len(CLASES)):
            eje.text(j, i, matriz[i, j], ha="center", va="center", fontsize=9)
plt.tight_layout()
plt.show()""")
c.code("""# Tiempo de inferencia por imagen (lote de 2: la imagen y su espejo; mediana de 30 repeticiones tras 5 de calentamiento)
def medir_latencia(modelo, repeticiones=30):
    modelo.eval()
    entrada = torch.randn(2, 3, TAMANO, TAMANO, device=DISPOSITIVO)
    tiempos = []
    with torch.no_grad():
        for i in range(repeticiones + 5):
            if DISPOSITIVO == "cuda":
                torch.cuda.synchronize()
            inicio = time.perf_counter()
            modelo(entrada)
            if DISPOSITIVO == "cuda":
                torch.cuda.synchronize()
            if i >= 5:
                tiempos.append((time.perf_counter() - inicio) * 1000)
    return statistics.median(tiempos)

print(f"{'arquitectura':<20}{'parámetros':>12}{'F1 macro prueba':>18}{'ms/imagen':>12}  ({DISPOSITIVO})")
for arquitectura, resultado in RESULTADOS.items():
    resultado["ms"] = medir_latencia(resultado["modelo"])
    parametros = sum(p.numel() for p in resultado["modelo"].parameters()) / 1e6
    print(f"{FABRICAS[arquitectura][0]:<20}{parametros:>10.1f} M{resultado['prueba']['f1_macro']:>18.4f}{resultado['ms']:>12.1f}")""")
c.md("""El tiempo medido aquí es el de PyTorch en el equipo donde corre el notebook. El que exige el enunciado se mide en el **equipo de la demostración** con ONNX Runtime (tareas V-03 y V-05).""")

c.md("""---
# Conclusiones
---""")
c.code("""# Resumen calculado con las salidas de este notebook
mejor = max(RESULTADOS, key=lambda a: RESULTADOS[a]["prueba"]["f1_macro"])
rapida = min(RESULTADOS, key=lambda a: RESULTADOS[a]["ms"])
print("Fuente:", FUENTE, "| dispositivo:", DISPOSITIVO, f"| épocas {EPOCAS_CABEZA}+{EPOCAS_AJUSTE}")
print("Mayor F1 macro de prueba:", FABRICAS[mejor][0], f"({RESULTADOS[mejor]['prueba']['f1_macro']:.4f})")
print("Más rápida:", FABRICAS[rapida][0], f"({RESULTADOS[rapida]['ms']:.1f} ms/imagen)")
for arquitectura, resultado in RESULTADOS.items():
    peor = min(resultado["prueba"]["por_clase"], key=lambda c: resultado["prueba"]["por_clase"][c][2])
    print(f"{FABRICAS[arquitectura][0]}: clase con menor F1 = {peor}")""")
c.md("""- El pipeline entrena y compara las dos arquitecturas con la **misma partición y la misma semilla**, elige la época solo con validación y evalúa la prueba una vez.
- Congelar las BatchNorm junto con la base es necesario: sin ello, la fase de cabeza degrada la validación aunque la pérdida baje.
- Con la fuente `fer2013` las cifras sirven **solo para validar el pipeline**: FER-2013 tiene imágenes de 48x48 en gris, partición al azar (sin personas) y pocas épocas. Una diferencia de pocas centésimas entre arquitecturas en una sola corrida no permite afirmar cuál es mejor.
- Las cifras del artículo saldrán de la fuente `propio`, con partición por persona, validación dejando fuera una persona (mínimo, mediana y máximo) y la latencia medida con ONNX Runtime en el equipo de la demostración.

### Referencias

- Goodfellow, I. J. et al. (2013). Challenges in Representation Learning: A Report on Three Machine Learning Contests. *ICONIP 2013*, LNCS 8228, 117-124.
- Howard, A. et al. (2019). Searching for MobileNetV3. *Proceedings of the IEEE/CVF ICCV*, 1314-1324.
- Tan, M. y Le, Q. V. (2019). EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. *Proceedings of ICML*, PMLR 97, 6105-6114.
- Ioffe, S. y Szegedy, C. (2015). Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *Proceedings of ICML*, PMLR 37, 448-456.""")


def guardar(ejecutar: bool = True) -> Path:
    for i, celda in enumerate(c.celdas):
        celda["id"] = f"celda-{i:03d}"
    nb = nbformat.v4.new_notebook(cells=c.celdas)
    nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}, "colab": {"provenance": []}, "accelerator": "GPU"}
    if ejecutar:
        if not (FER_LOCAL / "train").is_dir():
            raise SystemExit(f"Falta FER-2013 en {FER_LOCAL} (ver entrenamiento_vision/SPEC.md)")
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "sample_data").mkdir()
            (Path(tmp) / "sample_data" / "fer2013").symlink_to(FER_LOCAL)
            NotebookClient(nb, timeout=3600, kernel_name="python3", record_timing=False,
                           resources={"metadata": {"path": tmp}}).execute()
    nbformat.write(nb, DESTINO)
    return DESTINO


if __name__ == "__main__":
    print("Notebook:", guardar())

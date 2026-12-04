# SPEC — Entrenamiento de visión (Etapa 2)

> **Responsable:** Dev 1. Tareas V-01 a V-06 de `specs/etapa2/backlog.md`. Requisitos: `specs/etapa2/alcance_etapa2_spec.md` §3.1 y §3.2.

## Objetivo

Entrenar y comparar **dos** clasificadores de expresión facial con transfer learning (MobileNetV3 y EfficientNet-B0)
sobre la **misma** partición, y exportarlos al contrato de archivos que carga la app.

## Estructura

```
entrenamiento_vision/
  SPEC.md                 este archivo
  DATASET.md              documentación del conjunto (plantilla lista para llenar)
  requirements.txt        dependencias de entrenamiento con versión fija (torch, torchvision, onnx…) — V-02
  CONSENTIMIENTO.md       formulario a imprimir y firmar (se guarda fuera del repo)
  capturar.py             captura con la webcam, solo de personas en datos/personas.csv (V-01, listo)
  particionar.py          manifiesto.csv con hash, persona, clase y partición; --verificar (V-01, listo)
  test_datos.py           fuga por persona y por hash, mínimo de imágenes, clases por partición (CI)
  datos/personas.csv      persona,fecha_consentimiento,publicar,video,figuras (identificadores anónimos, versionado)
  datos/particion_personas.csv  opcional: persona,particion fijadas a mano
  recortar.py             recorte del rostro con YuNet y el código de la app (vision_facial/recorte.py) antes de entrenar;
                          datos/recortes/ (no versionado) y datos/recortes.csv; descarta y cuenta las fotos sin rostro (C1)
  test_recortar.py        mismo módulo y margen que la app, recorte guardado = entrada de la app, desactualizados (CI)
  datos.py                fuentes: manifiesto propio con sus recortes (verificado) y FER-2013 de desarrollo (V-02, listo)
  modelos.py              MobileNetV3-Large / EfficientNet-B0 con la última capa nueva; congelado en dos fases (V-02, listo)
  train.py                experimento() pura + guardar(); selección con validación, prueba una vez, latencia,
                          validación dejando fuera una persona (--por-persona) (V-02, listo)
  test_train.py           pruebas con imágenes sintéticas y modelos sin preentrenar (necesitan torch)
  exportar.py             ONNX + clases.json + preproceso.json + metricas.json; paridad PyTorch–ONNX ≤ 1e-4 y
                          ms_por_imagen con ONNX Runtime CPU (V-03, listo; falta correrlo con los datos propios)
  test_exportar.py        contrato, paridad con lote dinámico, preproceso = transformación de evaluación
  comparar.py             comparación justa de los dos modelos: tabla (por clase, por persona, ms ONNX), McNemar
                          exacto y ≥ 5 errores con imagen (errores.png + errores.md) (V-04, listo; falta con datos propios)
  test_comparar.py        justicia, McNemar con valores conocidos, selección de errores (sin torch: corre en la CI)
  notebook.ipynb          versión de Colab de V-02, autocontenida (listo; se regenera con herramientas/notebooks/vision_v02.py)
  paper.py                tablas y macros de cifras para docs_paper/generado/ desde los resultados propios (V-09)
  test_paper.py           cifras copiadas tal cual, huecos marcados, FER-2013 rechazado (CI)
  test_notebook.py        notebook válido, ejecutado, sin importar del repo y con los hiperparámetros de train.py (CI)
  datos/crudos/           imágenes originales (no versionadas; .gitignore) → se publican en el Release
  datos/manifiesto.csv    versionado: es lo que fija la partición
  salidas/                figuras y registros de entrenamiento (no versionados)
```

## Contrato de archivos con la app (`backend/features/vision_facial/modelos/<nombre>/`)

| Archivo | Contenido |
|---|---|
| `modelo.onnx` | Entrada `float32[N, 3, H, W]` ya normalizada; salida logits `[N, C]` (no versionado) |
| `clases.json` | Lista de clases en el orden de la salida, p. ej. `["felicidad", "tristeza", "sorpresa", "neutral"]` |
| `preproceso.json` | `{"tamano": [224, 224], "media": [...], "desviacion": [...], "recorte_margen": 0.15}` |
| `metricas.json` | `arquitectura`, `accuracy`, `f1_macro`, `ms_por_imagen`, métricas por clase, matriz de confusión, semilla, versión del manifiesto |

## Reglas (lecciones de la Etapa 1 aplicadas a imágenes)

- **Partición por persona**, nunca por archivo: dos fotos de la misma persona en entrenamiento y prueba son fuga.
  Deduplicar por hash (exacto) y revisar casi duplicados (cuadros consecutivos de una ráfaga).
- Selección de hiperparámetros solo con validación; la prueba se usa una vez.
- Con pocas personas, además de la partición fija, validación dejando fuera una persona cada vez: reportar mínimo,
  mediana y máximo (una cifra favorable no es la típica).
- Semillas fijas (`torch.manual_seed`, `numpy`, `random`, `torch.backends.cudnn.deterministic`).
- El video de prueba (V-06) es de una persona o escena que **no** está en el entrenamiento.
- Medir `ms_por_imagen` en el equipo de la demo (ONNX Runtime en CPU), no en Colab.

## Datos de desarrollo (no se entregan)

`datos/desarrollo/fer2013/` (Kaggle `msambare/fer2013`, ignorado en git) sirve **solo** para desarrollar el pipeline de
V-02 mientras se capturan los datos propios: 48×48 en gris, sin identificador de persona (no permite partir por persona)
y con licencia dudosa para redistribuir. Mapeo: happy→felicidad, sad→tristeza, surprise→sorpresa, neutral→neutral.
Ninguna métrica del paper sale de aquí. Descargar: `kaggle datasets download -d msambare/fer2013 -p entrenamiento_vision/datos/desarrollo/fer2013 --unzip`.

## Pipeline de entrenamiento (V-02)

- **Entorno:** `python3 -m venv venv-vision` y `requirements.txt` (torch para CPU en local; en Colab ya viene con CUDA).
  Pruebas: `venv-vision/bin/python -m pytest -q entrenamiento_vision` (la CI de la app no instala torch: omite `test_train.py`).
- **Fine-tuning en dos fases** (`modelos.py`): (1) cabeza nueva con la base congelada, `lr=1e-3`, 3 épocas; (2) los últimos
  3 bloques de `features` descongelados, `lr=1e-4`, hasta 6 épocas con parada tras 3 sin mejorar. AdamW y entropía cruzada.
- **Aumento** solo en entrenamiento (2026-11-23, más fuerte para que la emoción se reconozca en cualquier versión):
  recorte 70–100 %, espejo horizontal, desplazamiento ±10 %, rotación ±15°, escala 0.9–1.1, inclinación 5°, perspectiva
  (p = 0.2), brillo y contraste ±40 %, saturación, tono, gris (p = 0.1), desenfoque (p = 0.2) y oclusión de un 2–10 %
  (p = 0.25). Rangos moderados: más fuertes cortarían la boca o las cejas.
- **TTA:** al predecir se promedian las probabilidades de la imagen y su espejo (`Config.tta`, `--sin-tta` lo apaga);
  `exportar.py` lo escribe en `preproceso.json` (`"tta": ["original", "espejo"]`) y la app hace lo mismo en una sola
  llamada con lote de 2 (`rostros.vistas`). La latencia se mide con ese lote.
- **Robustez** (`metricas.json` → `robustez`): con el modelo ya elegido, accuracy, F1 macro y consistencia (la emoción no
  cambia respecto de la original) de la prueba en 13 versiones fijas (`VARIANTES`: espejo, desplazada, rotada ±15°,
  acercada, alejada, oscura, clara, bajo contraste, borrosa, gris y espejo + desplazada + rotada); `consistencia_todas` y
  `f1_macro_peor` lo resumen. No interviene en la selección.
- **Selección:** la época con mayor F1 macro de validación; la prueba se evalúa una sola vez con esos pesos (una prueba
  comprueba que cambiar las imágenes de prueba no altera el entrenamiento).
- **Salidas** en `salidas/<fuente>/<arquitectura>/` (no versionadas): `modelo.pt`, `metricas.json` (historial, validación,
  prueba por clase, matriz de confusión, ms por imagen en torch), `curvas.png`, `matriz_confusion.png`.
- `--por-persona` (solo datos propios): reentrena dejando fuera cada persona con las épocas elegidas y reporta mínimo,
  mediana y máximo del F1 macro.
- Uso: `python entrenamiento_vision/train.py --fuente fer2013|propio --arquitectura mobilenet_v3|efficientnet_b0 [--dispositivo cuda]`.
- **FER-2013 es solo de desarrollo** (ver arriba): sus `metricas.json` llevan una `advertencia` y no van al paper.
- **BatchNorm congeladas en modo evaluación** (`modelos.modo_entrenamiento`): con la base congelada, `model.train()` seguía
  actualizando las estadísticas de BatchNorm con imágenes muy distintas a ImageNet. Medido en FER-2013 (200 por clase,
  2 + 2 épocas, CPU, **una sola semilla**), F1 macro de validación tras la 1.ª época de cabeza y F1 macro de prueba:

  | Arquitectura | Sin corrección | Con corrección |
  |---|---|---|
  | MobileNetV3-Large | 0.137 · 0.436 | 0.400 · 0.584 |
  | EfficientNet-B0 | 0.226 · 0.513 | 0.422 · 0.565 |

  Son cifras de desarrollo para validar el pipeline, no para comparar las arquitecturas (V-04 lo hará con los datos
  propios y varias semillas). Latencia en torch CPU de esta máquina: 11.7 y 17.7 ms por imagen.

## Notebook de Colab (V-02)

- `notebook.ipynb`: subirlo a Colab con GPU y ejecutar todo. `FUENTE = "fer2013"` descarga FER-2013 con `kagglehub` (o pide
  `fer2013.zip`); `FUENTE = "propio"` pide `vision_propio.zip` con `manifiesto.csv`, `recortes.csv` y `recortes/`. Con GPU usa 3 + 6 épocas y
  1000 imágenes por clase de FER-2013; en CPU, 2 + 2 y 200.
- Las salidas guardadas son de CPU con FER-2013 (solo desarrollo), regeneradas el 2026-11-23 con el aumento fuerte y la
  TTA. La validación coincide exactamente con `train.py` con la misma configuración (`--por-clase 200`, 2 + 2 épocas;
  MobileNetV3: 0.4089, 0.4631, 0.4524, 0.5040); la prueba difiere porque el notebook usa 100 imágenes de prueba por clase
  y `train.py`, 200 (F1 macro 0.5406 contra 0.553).
- Robustez de esa corrida de `train.py` (FER-2013, solo desarrollo, una semilla): F1 macro 0.553 en la original, 0.553 en
  espejo (consistencia 1.0 **por construcción** de la TTA, no aprendida), ≥ 0.53 con desplazamiento, acercamiento,
  alejamiento, luz, contraste y gris, 0.44–0.46 rotada ±15° y 0.35 borrosa (el desenfoque de 5 px sobre 48 × 48 es mucho más
  fuerte que sobre un recorte de webcam). `consistencia_todas` 0.14. Con 2 + 2 épocas en CPU; repetir con KDEF y GPU.
- Regenerar: `venv-vision/bin/python herramientas/notebooks/vision_v02.py` (necesita `nbclient` e `ipykernel` en `venv-vision`).
- **Probado en Colab real (2026-11-21, T4, torch 2.14.1+cu130):** sin errores; `kagglehub` tomó FER-2013 de la caché de Colab
  (6000 imágenes, 3 + 6 épocas, unos 4 min por arquitectura). F1 macro de prueba: MobileNetV3 0.700 (5.9 ms/imagen en GPU) y
  EfficientNet-B0 0.725 (7.7 ms); la clase más difícil en ambas fue `neutral`. MobileNetV3 tuvo su mejor época en la última
  (ajuste 6): con los datos propios conviene revisar si más épocas ayudan. Una sola corrida de desarrollo: no va al paper.
  No se probó la ruta de `files.upload()` ni la fuente `propio`.

## Datos de terceros: KDEF (decisión del 2026-11-23)

Mientras no se puedan capturar fotos de personas, el conjunto es KDEF (ver `DATASET.md`):

1. Pedir KDEF en kdef.se (uso académico no comercial) y descomprimirlo en `entrenamiento_vision/datos/terceros/KDEF/`.
2. `python entrenamiento_vision/importar_kdef.py` (por defecto ángulos S, HL y HR; `--angulos S` solo de frente): copia a
   `datos/crudos/kdef_<sexo><número>/<clase>/` y registra a los actores en `personas.csv` sin permisos.
3. Seguir con los pasos 3 y 4 de abajo y `train.py --fuente propio` (la fuente `propio` es "el manifiesto"; el origen real
   queda en `origen_datos`).
4. **Entrenar en Colab** (la CPU local es limitada): `colab_entrenar.ipynb` con `vision_kdef_colab.zip` (código, CSV,
   `datos/recortes/` y el `recorte.py` + YuNet de la app que verifican la huella; sin `crudos/` ni `terceros/`), armado en
   `datos/terceros/colab/` (ignorado: lleva imágenes de KDEF). Subirlo solo al Drive privado. Conserva el torch de Colab y
   fija el resto. Devuelve `salidas_propio.zip`; `exportar.py` y `comparar.py` se corren en local (comprobado: la huella de
   los datos del zip es la misma que la local, `c0473c4625f6`).

**Primera corrida con KDEF (2026-11-23, Colab T4, torch 2.14.1+cu130, una semilla, sin `--por-persona`):**

| | MobileNetV3-L | EfficientNet-B0 |
|---|---|---|
| F1 macro validación (elige el predeterminado) | 0.909 | **0.950** |
| Prueba: accuracy / F1 macro | 0.941 / 0.942 | 0.937 / 0.937 |
| Clase más difícil (F1 de prueba) | neutral 0.906 | neutral 0.883 |
| Robustez: peor F1 (versión) / consistencia en todas | 0.912 (gris) / 0.81 | 0.924 (gris) / 0.86 |
| ms/imagen ONNX CPU (esta máquina, lote de 2 por la TTA) | 6.7 | 16.6 |

McNemar exacto p = 1.0 (17 discrepancias) y prueba de signo por persona p = 1.0: sin diferencia demostrable; la app usa
EfficientNet-B0 por el F1 de validación. Rotaciones de ±15°, desplazamiento, acercamiento, luz y desenfoque quedan en
F1 ≥ 0.92 con KDEF (con FER-2013 en CPU caían a 0.35–0.46). Pendiente para el paper: `--por-persona` y varias semillas.
Los resultados (`salidas/propio/`) vienen de `salidas_propio.zip`, guardado en `datos/terceros/colab/` (ignorado).

## Cómo completar V-01

1. Imprimir `CONSENTIMIENTO.md`, firmarlo y registrar `pNN,AAAA-MM-DD,si|no,si|no,si|no` (publicar, video, figuras)
   en `datos/personas.csv`.
2. `pip install -r entrenamiento_vision/requirements.txt` y `python entrenamiento_vision/capturar.py --persona pNN`
   (varias sesiones cortas con luz y fondo distintos; objetivo ≥ 6 personas y ~75 imágenes por clase en total).
3. `python entrenamiento_vision/particionar.py`: escribe `datos/manifiesto.csv`, imprime la tabla para `DATASET.md`
   y falla si hay fuga o faltan imágenes. Versionar el manifiesto; las imágenes van al Release.
4. `python entrenamiento_vision/recortar.py`: recorta el rostro de cada foto como la app (YuNet, el más grande, margen 0.15),
   descarta las que no tienen rostro e informa cuántas por persona y clase. `train.py --fuente propio` entrena **solo** con
   estos recortes y falla si faltan, si son de otra versión del manifiesto o si se hicieron con otro `recorte.py`,
   otro YuNet u otro margen (columna `huella`; volver a correrlo), y si un PNG falta o no es el que escribió
   (`sha256_recorte`). Versionar `recortes.csv`. `train.py` guarda en `metricas.json` la huella de `manifiesto.csv` y
   `recortes.csv` (`manifiesto_sha256`); `exportar.py` la copia y no exporta si los datos cambiaron desde entonces.
   Para Colab, `vision_propio.zip` lleva `manifiesto.csv`, `recortes.csv` y `recortes/`.

## Criterios de aceptación

- [ ] ≥ 200 imágenes, ≥ 2 clases (objetivo: ~300 en 4 clases), `DATASET.md` completo
- [x] Prueba automática: ninguna persona ni hash aparece en dos particiones (`test_datos.py`, en la CI)
- [x] Pipeline con dos arquitecturas, misma partición y semillas; accuracy, matriz de confusión y P/R/F1 por clase (V-02, probado con FER-2013)
- [ ] Las dos arquitecturas entrenadas con el conjunto propio (V-03, V-04)
- [x] Estrategia de fine-tuning definida (capas congeladas, tasa de aprendizaje, aumento); falta justificarla con resultados en `analisis.md`
- [ ] Exportación ONNX que carga `ClasificadorPropio` (V-05) y mismo resultado que PyTorch (tolerancia 1e-4)
  (exportación y paridad listas en `exportar.py`; la carga en la app es V-05)
- [ ] ≥ 1 video propio clasificado a ≥ 5 FPS en el equipo de la demo (no cumplido: faltó implementar que el modelo detecte objetos y cuente cuántas veces aparecen en un video; limitación declarada en el paper)

## Modelos provisionales (FER-2013, solo desarrollo)

`python entrenamiento_vision/exportar.py --fuente fer2013 --arquitectura <arq>` escribe
`modelos/<arq>_fer2013_desarrollo/` con la `advertencia` en su `metricas.json`. Sirven para desarrollar V-05 y V-06
(carga del ONNX, latencia, FPS) mientras faltan las capturas; **no se versionan ni van al paper ni al Release**.
Medido en la máquina de desarrollo (Linux, CPU): MobileNetV3 3.23 ms/imagen, EfficientNet-B0 7.02 ms/imagen
(diferencia con PyTorch 3.0e-6 y 1.8e-6). La cifra del paper se mide en el equipo de la demo.

## Comparación (V-04)

`comparar.py --fuente <fuente>` lee `salidas/<fuente>/{mobilenet_v3,efficientnet_b0}/metricas.json` y falla si la
comparación no es justa: otra fuente, otra configuración (salvo dispositivo y trabajadores), otro número de imágenes,
otras imágenes de prueba o en otro orden, u otras personas en la validación por persona. `train.py` guarda en
`prueba.predicciones` la clase predicha y la confianza de cada imagen, que alimentan:

- **McNemar exacto** (binomial bilateral) sobre las imágenes en que los modelos discrepan: con pocas imágenes de prueba,
  una diferencia de accuracy de unos puntos suele no ser significativa; no se afirma que un modelo es mejor sin él.
- **Errores:** primero los que fallan ambos y con más confianza; luego un ejemplo por cada par (real, predicha) antes de
  repetir. `errores.md` deja la columna "Posible causa" para el análisis manual (iluminación, pose, expresión ambigua…).

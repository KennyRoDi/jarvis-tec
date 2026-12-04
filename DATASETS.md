# Datasets, datos de terceros y atribuciones

El código del repositorio es [MIT](LICENSE). **Los datos y modelos de terceros conservan su licencia original**; este
archivo dice de dónde sale cada uno. La columna "Licencia" es la que declara la fuente según la información del equipo y
debe **verificarse en la página de origen antes de reutilizar o redistribuir** los datos; donde dice *por verificar*, el
equipo no ha confirmado la licencia. Si eres autor de alguno de estos datos y quieres que se retire, abre un issue.

## Etapa 1: diez modelos de aprendizaje automático

Cada `dataset.csv` está en `backend/features/modelo_XX_<slug>/`. El S&P 500 completo (`data/all_stocks_5yr.csv`) no se
versiona: se descarga con `bash data/descargar_datasets.sh` (requiere token de Kaggle).

| Modelo | Fuente | Licencia o términos declarados | Redistribución |
|---|---|---|---|
| 01 Bitcoin | [Kaggle `team-ai/bitcoin-price-prediction`](https://www.kaggle.com/team-ai/bitcoin-price-prediction) | **CC0: Public Domain** (ficha de Kaggle); los datos vienen de CoinMarketCap | Permitida |
| 02 Autos | [`amankharwal/Website-data`](https://github.com/amankharwal/Website-data) (`car data.csv`) | Sin licencia (el repositorio no tiene `LICENSE`) | **No permitida**, salvo permiso |
| 03 Vino | [Kaggle `rajyellow46/wine-quality`](https://www.kaggle.com/rajyellow46/wine-quality) | «Other (specified in description)»; la descripción dice que se descargó de UCI (original CC BY 4.0) | Con atribución a Cortez et al. (2009) y UCI |
| 04 Churn | [IBM `telco-customer-churn-on-icp4d`](https://github.com/IBM/telco-customer-churn-on-icp4d) (`data/Telco-Customer-Churn.csv`; muestra ficticia) | Apache 2.0 en el repositorio (archivado desde 2024-07-22); no aclara si cubre el CSV | Probable, con la ambigüedad indicada |
| 05 ACV | [Kaggle `fedesoriano/stroke-prediction-dataset`](https://www.kaggle.com/fedesoriano/stroke-prediction-dataset) | **Data files © Original Authors** (ficha de Kaggle); fuente original declarada confidencial | **No permitida**, salvo permiso |
| 06 Hepatitis | [Kaggle `fedesoriano/hepatitis-c-dataset`](https://www.kaggle.com/fedesoriano/hepatitis-c-dataset) | «Database: Open Database, Con…» (texto cortado en la ficha); datos de UCI (CC BY 4.0) | Con atribución; leer el texto completo |
| 07 Cirrosis | [Kaggle `fedesoriano/cirrhosis-prediction-dataset`](https://www.kaggle.com/fedesoriano/cirrhosis-prediction-dataset) (ensayo de la Clínica Mayo; Fleming y Harrington) | **Data files © Original Authors** (ficha de Kaggle) | **No permitida**, salvo permiso |
| 08 Grasa corporal | [Kaggle `fedesoriano/body-fat-prediction-dataset`](https://www.kaggle.com/fedesoriano/body-fat-prediction-dataset) | **Data files © Original Authors** (ficha de Kaggle); la ficha lo presenta para uso educativo (Penrose et al.) | **No permitida**, salvo permiso |
| 09 Aguacate | [Kaggle `neuromusic/avocado-prices`](https://www.kaggle.com/neuromusic/avocado-prices) | «Database: Open Database, Con…» (texto cortado en la ficha); datos del Hass Avocado Board | Con atribución; leer el texto completo |
| 10 S&P 500 | [Kaggle `camnugent/sandp500`](https://www.kaggle.com/camnugent/sandp500) | **CC0: Public Domain** (ficha de Kaggle) | Permitida |

> **Estado de la verificación (2026-12-04):** las licencias de Kaggle (01, 03, 05, 06, 07, 08, 09 y 10) y el
> repositorio de IBM (04) se leyeron en sus páginas. No se pudo completar la licencia del 02 (autos; el repositorio no
> la declara) ni el texto completo del 06 y el 09 (la ficha lo corta). **Esos conjuntos fueron proporcionados por el
> docente** como material del curso; se conservan en el repositorio por el momento.
>
> **Nota:** los `dataset.csv` de los modelos 02, 05, 07 y 08 tienen redistribución no permitida o restringida según la
> tabla. Se conservan **por ahora**, por ser material académico del curso. Si el repositorio se usa fuera del curso, la
> alternativa segura es quitarlos y dejar solo el script de descarga (`data/descargar_datasets.sh`).

Los datos de salud (05, 06, 07 y 08) son de investigación y **no** sirven para decisiones clínicas; los modelos son
ejercicios académicos.

## Etapa 2: visión (expresiones faciales)

- **KDEF** (*Karolinska Directed Emotional Faces*; Lundqvist, Flykt y Öhman, 1998): 70 actores. **Las imágenes no están en
  el repositorio ni en el Release y no se redistribuyen**: se piden a los autores en <https://kdef.se>. Solo se versionan
  los nombres de archivo y las huellas SHA-256 (`entrenamiento_vision/datos/manifiesto.csv` y `recortes.csv`) y el
  script `entrenamiento_vision/importar_kdef.py`. Términos de uso de KDEF (leídos en kdef.se, «Using and publishing KDEF
  and AKDEF», 2026-12-04):
  - Solo para **investigación científica no comercial**.
  - **No se pueden redistribuir** los estímulos sin consentimiento escrito del titular (Karolinska Institutet, sección de
    Psicología), ni usarlos o redistribuirlos abiertamente en aplicaciones, servicios web o similares.
  - Hay que citar: Lundqvist, D., Flykt, A. y Öhman, A. (1998). *The Karolinska Directed Emotional Faces - KDEF*, CD ROM,
    Department of Clinical Neuroscience, Psychology section, Karolinska Institutet, ISBN 91-630-7164-9
    (`docs_latex/referencias.bib`, `Lundqvist1998`).
  - Si un estímulo aparece en una figura de un artículo, se indica su identificador (p. ej. `F01HAS`). La figura de errores
    del paper (`docs_paper/figuras/vision_errores.png`) no muestra rostros, solo etiquetas.
  - Los modelos publicados en el Release se entrenaron con KDEF. Los términos hablan de los **estímulos**, no de modelos
    entrenados con ellos, pero no aclaran si publicarlos abiertamente en una aplicación está permitido: **conviene pedir
    confirmación escrita al titular** (contacto en kdef.se) antes de difundir el repositorio más allá del curso.
- **FER-2013:** solo se usó para desarrollo de las herramientas. No se entrega ni se publica.
- **Datos propios:** no se capturaron fotos ni videos de personas; no hay consentimientos registrados porque no hay datos
  propios de rostros (`entrenamiento_vision/CONSENTIMIENTO.md` es una plantilla).
- Detalle y justificación en `entrenamiento_vision/DATASET.md`.

## Etapa 2: voz

- 100 audios propios en español de Costa Rica, un solo hablante (`h01`), grabados el 2026-11-22 con su consentimiento. **Los
  audios no se publican.** En el repositorio están las frases (`entrenamiento_voz/frases.txt`) y sus transcripciones.
- `backend/features/asistente_voz/muestras/comando_bitcoin.wav` es voz sintética generada con Azure (`es-CR-JuanNeural`).
- Detalle en `entrenamiento_voz/DATASET.md`.

## Modelos y recursos preentrenados

| Recurso | Uso | Licencia |
|---|---|---|
| YuNet (OpenCV Zoo, `face_detection_yunet_2023mar.onnx`) | Detección de rostros; versionado en el repositorio | MIT (`backend/features/vision_facial/yunet/LICENSE`) |
| XLS-R 300M | Punto de partida del modelo de voz | ver la ficha del modelo en Hugging Face |
| MobileNetV3-L, EfficientNet-B0 (pesos de torchvision) | Punto de partida de los modelos de visión | ver la documentación de torchvision |

## Otros

- `frontend/public/audio/intro.mp3`: pista electrónica sintética de autoría propia (CC0), generada con
  `herramientas/generar_intro.py`. Reemplaza a un audio con derechos de autor que estaba en versiones anteriores (2026-12-04).
- `backend/features/vision_facial/muestras/rostro.jpg`: foto oficial de Grace Hopper (Marina de EE. UU., dominio público).

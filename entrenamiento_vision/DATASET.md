# Conjunto de imágenes — expresión facial (plantilla)

> Llenar en la tarea V-01. Lo exige el enunciado (§3.1): fuente, licencia, procedimiento de etiquetado,
> número de ejemplos por clase y preprocesamiento aplicado. Si hay personas, su consentimiento.

## Fuente

| Origen | Cantidad | Licencia | Notas |
|---|---|---|---|
| Capturas propias (webcam, `capturar.py`) | _por completar_ | Propia del equipo | Con consentimiento firmado |
| _Conjunto público opcional_ | _por completar_ | _verificar_ | Solo si su licencia permite el uso académico y la redistribución |

## Personas y consentimiento

- Número de personas: _por completar_. Cada persona tiene un identificador anónimo (`p01`, `p02`…).
- Los formularios de consentimiento firmados se guardan **fuera** del repositorio.

## Procedimiento de etiquetado

_Por completar_: quién etiqueta, instrucción dada a cada persona (expresión posada), revisión cruzada, criterio para
descartar imágenes ambiguas.

## Ejemplos por clase y partición

| Clase | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| felicidad | | | | |
| tristeza | | | | |
| sorpresa | | | | |
| neutral | | | | |
| **Total** | | | | |

Partición **por persona** (70/15/15 aproximado): _listar qué personas van en cada partición_.

## Preprocesamiento

Lo que hace la app (`backend/features/vision_facial/rostros.py`, V-05) y debe hacer igual el entrenamiento:

1. Abrir con Pillow y `convert("RGB")` (sin rotar por EXIF, como `datos.abrir`).
2. Detectar con YuNet (`face_detection_yunet_2023mar.onnx`, umbral 0.9, NMS 0.3) y tomar el rostro de mayor área.
3. Recortar con `recorte_margen` (0.15) de cada lado, proporcional al ancho y al alto del rostro, sin salirse de la imagen.
4. Redimensionar a 224 × 224 con el bilineal de Pillow (`T.Resize` sobre una imagen PIL), `× 1/255` y normalizar con la
   media y la desviación de ImageNet.

Los pasos 1 y 4 coinciden con la transformación de evaluación de `train.py` hasta 7e-7 **solo con la misma versión de
Pillow** (13.0.0 en los dos `requirements.txt`: con 12.3.0 el redimensionado difiere en 1/255 en el 18 % de los píxeles).
Los pasos 2 y 3 los aplica `recortar.py` a las fotos **antes de entrenar**, con el mismo código de la app
(`vision_facial/recorte.py`): escribe `datos/recortes/` (PNG, no versionado) y `datos/recortes.csv` (versionado). Las fotos
sin rostro se descartan, como en la app; _por completar_: cuántas por persona y clase (lo imprime `recortar.py`).
FER-2013 ya viene recortado y no pasa por este paso.
El aumento de datos es solo para el entrenamiento.

## Video de prueba

| Archivo | Duración | FPS | Persona o escena | ¿Está en el entrenamiento? |
|---|---|---|---|---|
| _por completar_ | | | | No |

El video no se versiona (es un dato personal: misma regla de consentimiento que las fotos). Grabarlo con la webcam
(mp4 o webm, 10–30 s, las 4 expresiones), en el equipo de la demo medir con

    cd backend && python -m features.vision_facial.medir_video ruta/al/video.mp4

y versionar el `entrenamiento_vision/latencia.json` que escribe (equipo, FPS del video y latencia de la cámara por modelo,
`cumple_5_fps`). Sin el video propio ni la máquina de la demo, el archivo no se genera: no sirve una medición de otro equipo.

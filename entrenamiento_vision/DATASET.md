# Conjunto de imágenes — expresión facial (plantilla)

> Llenar en la tarea V-01. Lo exige el enunciado (§3.1): fuente, licencia, procedimiento de etiquetado,
> número de ejemplos por clase y preprocesamiento aplicado. Si hay personas, su consentimiento.

## Fuente

| Origen | Cantidad | Licencia | Notas |
|---|---|---|---|
| KDEF (Lundqvist, Flykt y Öhman, 1998; `Lundqvist1998` en `referencias.bib`), importado con `importar_kdef.py` | 1676 (S, HL y HR; ver abajo) | Uso académico no comercial; **no** se redistribuye | 70 actores (35 mujeres, 35 hombres) en dos sesiones; expresiones posadas, fondo uniforme |
| Capturas propias (webcam, `capturar.py`) | 0 por ahora | Propia del equipo | Con consentimiento firmado; se pueden sumar más adelante sin cambiar el código |

**Decisión (2026-11-23):** por ahora no se pueden capturar fotos de personas, así que el conjunto de imágenes es KDEF.
`importar_kdef.py` toma HA → felicidad, SA → tristeza, SU → sorpresa y NE → neutral (descarta miedo, enojo y asco) y los
ángulos de frente y medio perfil (S, HL, HR; YuNet casi no detecta el perfil completo). **Cada actor es una persona con
sus dos sesiones juntas** (`kdef_f01` reúne `AF01` y `BF01`), así la partición por persona no deja el mismo rostro en
entrenamiento y prueba. `train.py` guarda `origen_datos` (`kdef`, `capturas propias` o ambos) en `metricas.json`.

**Importación del 2026-11-23** (`KDEF_and_AKDEF.zip`, 5262 archivos; solo se usa la carpeta `KDEF/`, 4900 fotos de
562 × 762; la documentación del paquete, `ReadThis/KDEF.DOC` y `References.txt`, confirma la cita y el formato de los
nombres). Uso permitido: académico no comercial; copyright de la Psychology section, Department of Clinical Neuroscience,
Karolinska Institutet. El zip y la carpeta descomprimida viven en `datos/terceros/` (ignorada por git, igual que
`datos/crudos/` y `datos/recortes/`; además `.gitignore` ignora `KDEF_and_AKDEF*.zip` en cualquier carpeta).

| Paso | Imágenes | Detalle |
|---|---|---|
| Fotos de KDEF | 4900 | 70 actores × 2 sesiones × 7 expresiones × 5 ángulos |
| Sin expresión usada (miedo, enojo, asco) | −2100 | |
| Perfil completo (FL, FR) | −1120 | YuNet casi no los detecta |
| Nombre fuera del patrón | −2 | `AF31/AF31V.JPG` y `AM31/AM31H.JPG` ocupan el lugar de `AF31SAHL` y `AM31SUHR`, que faltan; no se adivina su etiqueta |
| Importadas | 1678 | felicidad 420, tristeza 419, sorpresa 419, neutral 420 |
| Duplicado exacto entre actores | −1 | `BF13NEHR` es byte a byte igual a `AF11NEHL` (error del propio KDEF); `particionar.py` conserva la de f11 |
| Sin rostro detectado por YuNet | −1 | `kdef_f11`, neutral |
| **Conjunto final** | **1676** | 70 actores: 49 en entrenamiento, 11 en validación, 10 en prueba |
Las fotos de KDEF no se versionan ni van al Release (la licencia no permite redistribuirlas): para reproducir hay que
pedir KDEF en kdef.se y correr `importar_kdef.py`; `manifiesto.csv` y `recortes.csv` (versionados) fijan la partición.

## Personas y consentimiento

- KDEF: los actores dieron su consentimiento a KDEF; se registran en `personas.csv` como `kdef_fNN`/`kdef_mNN` con
  `fecha_consentimiento = licencia_kdef` y sin permiso de publicar, video ni figuras.
- Número de personas propias: _por completar_. Cada persona tiene un identificador anónimo (`p01`, `p02`…).
- Los formularios de consentimiento firmados se guardan **fuera** del repositorio.

## Procedimiento de etiquetado

_Por completar_: quién etiqueta, instrucción dada a cada persona (expresión posada), revisión cruzada, criterio para
descartar imágenes ambiguas.

## Ejemplos por clase y partición

| Clase | Entrenamiento | Validación | Prueba | Total |
|---|---|---|---|---|
| felicidad | 294 | 66 | 60 | 420 |
| tristeza | 293 | 66 | 60 | 419 |
| sorpresa | 294 | 66 | 59 | 419 |
| neutral | 293 | 65 | 60 | 418 |
| **Total** | 1174 | 263 | 239 | 1676 |

Partición **por persona** (70/15/15 aproximado, semilla 42, `datos/manifiesto.csv`), con las fotos que tienen rostro:

- entrenamiento (49): kdef_f01, f04, f05, f07–f12, f16, f17, f19–f26, f28–f31, f33–f35, kdef_m02, m05–m10, m12, m14–m19,
  m21, m22, m24, m27, m28, m30, m32–m34
- validación (11): kdef_f02, f13, f14, f15, f32, kdef_m03, m20, m23, m25, m26, m35
- prueba (10): kdef_f03, f06, f18, f27, kdef_m01, m04, m11, m13, m29, m31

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
El aumento de datos es solo para el entrenamiento (ver `SPEC.md`: espejo, desplazamiento, rotación, escala, luz, desenfoque y oclusión). Al predecir, la app y la evaluación promedian la imagen y su espejo (TTA).

## Video de prueba

| Archivo | Duración | FPS | Persona o escena | ¿Está en el entrenamiento? |
|---|---|---|---|---|
| _por completar_ | | | | No |

El video no se versiona (es un dato personal: misma regla de consentimiento que las fotos). Grabarlo con la webcam
(mp4 o webm, 10–30 s, las 4 expresiones), en el equipo de la demo medir con

    cd backend && python -m features.vision_facial.medir_video ruta/al/video.mp4

y versionar el `entrenamiento_vision/latencia.json` que escribe (equipo, FPS del video y latencia de la cámara por modelo,
`cumple_5_fps`). Sin el video propio ni la máquina de la demo, el archivo no se genera: no sirve una medición de otro equipo.

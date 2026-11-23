# Conjunto de audios — comandos de JarvisTEC

> Llenar en la tarea A-01. Lo exige el enunciado (§3.1): fuente, licencia, procedimiento de etiquetado, número de
> ejemplos y preprocesamiento. Si hay personas, su consentimiento.

## Fuente

| Origen | Audios | Licencia | Notas |
|---|---|---|---|
| Grabaciones propias (español de Costa Rica) | 100 | Propia del equipo | Grabadas el 2026-11-22; con consentimiento |
| _Common Voice en español (opcional, solo como apoyo)_ | 0 (no se usó) | CC0-1.0 | Indicar versión y subconjunto si se agrega |

## Hablantes y consentimiento

- Número de hablantes: 1 (`h01`; identificadores anónimos `h01`, `h02`…). Con un solo hablante, la validación mide frases no vistas
  pero **no** un hablante no visto: es una limitación que se debe reportar junto al WER y el CER.
- Los formularios de consentimiento firmados se guardan **fuera** del repositorio.

## Frases y transcripción

- Origen de las frases: `frases.txt`, 100 frases: 85 con los comandos de los 10 modelos de la Etapa 1 (todas activan su modelo con `comandos.interpretar`) y 15 generales (activación y modos de la interfaz). 20 de validación, 2 por modelo.
- Grabación: con una herramienta de apoyo local (Python + `sounddevice`, no incluida en el repositorio). Mostraba cada frase de `frases.txt` en orden, grababa con el micrófono hasta que el hablante indicaba el final, permitía escuchar y repetir, y rechazaba o avisaba las tomas de menos de 0.5 s o más de 15 s, saturadas (pico ≥ 32 000 de 32 767) o casi en silencio (volumen medio < −45 dBFS). Cada toma aceptada se guardó como `datos/crudos/NNN_hXX.wav` (número de frase y hablante) y se anotó en `datos/transcripciones.csv` (archivo, hablante, frase_id, texto, texto_normalizado, particion, duracion_s).
- Normalización: la misma regla que `asistente_voz/comandos.normalizar` de la app: minúsculas, sin tildes ni signos, espacios simples ("mañana" → "manana"). Los números se escriben en palabras en `frases.txt`.
- Revisión: el propio hablante escuchó cada toma al grabarla y la repitió si no coincidía con el texto; la transcripción es el texto leído de `frases.txt` (no un dictado), así que no hay errores de tecleo. `verificar_datos.py` comprueba que cada transcripción sea la frase de su `frase_id`. No hubo un segundo revisor.

## Formato y preprocesamiento

WAV PCM 16 bits, 16 kHz, mono, grabado directamente a 16 kHz (si el micrófono no lo admitiera, la herramienta remuestrea con
`scipy.signal.resample_poly`). Duración de 1.90 a 6.66 s (mediana 3.7 s); volumen medio de −32.8 a −26.4 dBFS; ninguna toma
saturada ni duplicada (SHA-256 de las muestras).

- **Micrófono:** SteelSeries Sonar, con supresión de ruido por software: entre palabras deja silencio digital exacto (18–34 % de
  muestras en cero). Si la app se usa con otro micrófono, la diferencia de canal es un riesgo a medir.
- **Silencios:** 0.2 a 1.2 s de silencio al inicio (mediana 0.46 s) y ninguno al final: la grabación se detenía al terminar la
  frase. No se recortaron silencios.
- **Aumento (solo entrenamiento, modelo A; `ctc.py`):** en cada época y para cada audio, perturbación de velocidad 0.9 / 1.0 / 1.1
  (Ko et al., 2015), ruido blanco a 15–30 dB de SNR con probabilidad 0.5 (simula otro micrófono, porque este deja silencio
  digital) y SpecAugment sin deformación temporal (Park et al., 2019): 2 franjas de hasta 12 bandas y 2 tramos de hasta 8 %
  del audio. La validación nunca se aumenta.

## Partición

| Partición | Audios | Hablantes | Frases distintas | Duración total |
|---|---|---|---|---|
| Entrenamiento | 80 | 1 | 80 | 286.3 s (4.8 min) |
| Validación | 20 | 1 | 20 | 86.4 s (1.4 min) |

Ninguna frase de validación aparece en el entrenamiento. Lo comprueba, junto con el formato, la duración, la normalización
y que no haya audios duplicados ni sin transcripción:

```
python entrenamiento_voz/verificar_datos.py               # con los audios del Release en datos/crudos/
python entrenamiento_voz/verificar_datos.py --sin-audios  # solo frases.txt y transcripciones.csv
```

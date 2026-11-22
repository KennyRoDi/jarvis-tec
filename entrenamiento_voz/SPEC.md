# SPEC — Entrenamiento de voz con CTC (Etapa 2)

> **Responsable:** Dev 2. Tareas A-01 a A-05 de `specs/etapa2/backlog.md`. Requisitos: `specs/etapa2/alcance_etapa2_spec.md` §3.1 y §3.3.

## Objetivo

Entrenar un reconocedor de voz con pérdida CTC con ≥ 100 audios propios y evaluarlo con WER y CER en validación no
vista. Dos modelos: **A** (CNN + BiGRU desde cero, al estilo DeepSpeech2) y **B** (wav2vec2 / XLS-R autosupervisado
ajustado con CTC). Exportar el elegido al contrato de archivos que carga la app.

## Estructura

```
entrenamiento_voz/
  SPEC.md                 este archivo
  DATASET.md              documentación del conjunto: fuente, procedimiento, formato y partición
  requirements.txt        dependencias de entrenamiento con versión fija (torch, transformers, onnx…; se suman las de A-02)
  frases.txt              frases a grabar (particion | texto): comandos de Jarvis y frases generales (A-01)
  verificar_datos.py      formato WAV 16 kHz mono, duración de 0.5 a 15 s, transcripción normalizada, partición sin fuga (A-01)
  medir_latencia.py       latencia en CPU de los candidatos sin entrenar → latencia_sin_entrenar.json (semana 1)
  test_verificar_datos.py sus pruebas: `cd entrenamiento_voz && pytest` (la CI solo corre `backend/`)
  train_ctc.py            --modelo desde_cero|xlsr; entrenar() pura + escritura aparte (A-02, A-03)
  exportar.py             ONNX + vocabulario.json + featurizador.json + metricas.json (A-05)
  notebook.ipynb          versión de Colab autocontenida
  datos/crudos/           audios originales (no versionados) → se publican en el Release
  datos/transcripciones.csv  archivo, hablante, frase_id, texto normalizado, partición (versionado)
  salidas/                curvas de pérdida y ejemplos de decodificación (no versionados)
```

## Contrato de archivos con la app (`backend/features/asistente_voz/modelos/ctc/`)

| Archivo | Contenido |
|---|---|
| `modelo.onnx` | Entrada: forma de onda `float32[1, T]` 16 kHz (modelo B) o espectrograma (modelo A, ver `featurizador.json`); salida log-probabilidades `[1, T', V]` (no versionado) |
| `vocabulario.json` | Símbolos en el orden de la salida; índice 0 = blank de CTC; `" "` separa palabras |
| `featurizador.json` | `{"tipo": "onda" \| "mel", "frecuencia": 16000, ...parámetros del mel}` |
| `metricas.json` | `nombre`, `wer_val`, `cer_val`, curvas, ejemplos de aciertos y fallos, semilla |

## Reglas

- Normalización de texto única (`normalizar()` compartida con la evaluación): minúsculas, sin puntuación, números en
  palabras, tildes conservadas o eliminadas, pero lo mismo en entrenamiento y evaluación.
- La validación no comparte **frases** con el entrenamiento (si no, el WER mide memoria); si hay ≥ 3 hablantes, dejar uno fuera.
- Reportar WER/CER crudo y, aparte, el acierto de **intención** tras la corrección contra los comandos (A-04).
- No partir de un modelo ya ajustado para reconocer español: el modelo B parte de pesos autosupervisados.
- Medir la latencia en el equipo de la demo **en la semana 1** con el modelo sin entrenar (no depende de los pesos).

## Latencia sin entrenar (2026-11-22)

`medir_latencia.py` en el equipo de la demo (Windows 11, AMD de 16 hilos lógicos, 8 hilos de torch, solo CPU): pesos
preentrenados + capa CTC al azar de 30 símbolos, audio real de validación, 2 pasadas de calentamiento y 10 medidas.
Incluye normalizar la onda y la decodificación voraz; no incluye convertir el audio a WAV ni la petición HTTP.

| Modelo | Parámetros | ONNX | 5 s de audio, ONNX Runtime (mediana / p95) | 10 s, ONNX Runtime | 5 s, PyTorch |
|---|---|---|---|---|---|
| XLS-R 300M (modelo B) | 315.5 M | 1.2 GB | 0.71 / 0.84 s | 1.49 / 2.14 s | 0.92 / 1.15 s |
| wav2vec2-base (plan B) | 94.4 M | 360 MB | 0.34 / 0.40 s | 0.61 / 0.64 s | 0.46 / 0.64 s |

- **Decisión: XLS-R 300M sigue como modelo B.** Transcribe 5 s en 0.84 s en el peor caso medido, unas 6 veces dentro del
  límite de 5 s; wav2vec2-base queda como respaldo si la latencia con el modelo entrenado o en la app (ffmpeg, HTTP) sube.
- El ONNX exportado da las mismas salidas que PyTorch (diferencia máxima 2.5·10⁻⁵ en los logits; la misma letra en cada cuadro).
- Con 10 medidas, el p95 es prácticamente el máximo. El ONNX de XLS-R pesa 1.2 GB: va al Release, no a git; si molesta
  para instalar, la cuantización a int8 lo reduce a cerca de la cuarta parte (a medir su efecto en el WER).

## Criterios de aceptación

- [x] ≥ 100 audios WAV 16 kHz mono con transcripción normalizada (100, 2026-11-22)
- [ ] `DATASET.md` completo (faltan la revisión de las transcripciones y el aumento de datos)
- [x] `verificar_datos.py` en verde (formato, duración, partición sin frases compartidas)
- [ ] Modelo A y modelo B con curvas de pérdida y WER/CER de validación
- [ ] Ejemplos de aciertos y fallos analizados; aumento de datos y preentrenamiento justificados
- [ ] `TranscriptorPropio` (A-05) < 5 s para 5 s de audio en el equipo de la demo

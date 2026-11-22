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
  ctc.py                  vocabulario, espectrograma mel (numpy), aumento de datos, WER/CER y carga de audios (A-02)
  modelo_desde_cero.py    red del modelo A: 2 convoluciones + 2 BiGRU (A-02)
  train_ctc.py            --modelo desde_cero|xlsr; entrenar() pura + escritura aparte (A-02, A-03)
  test_ctc.py             pruebas del modelo A; la de `reproduce` reentrena (≈ 25 min): `pytest -m "not reproduce"`
  resultados/<modelo>/    metricas.json, experimento_semillas.json y figuras/curvas.png (versionados)
  exportar.py             ONNX + vocabulario.json + featurizador.json + metricas.json (A-05)
  notebook.ipynb          versión de Colab autocontenida
  datos/crudos/           audios originales (no versionados) → se publican en el Release
  datos/transcripciones.csv  archivo, hablante, frase_id, texto normalizado, partición (versionado)
  salidas/modelos/        pesos entrenados (.pt, no versionados)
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

## Modelo A: CNN + BiGRU desde cero (A-02, 2026-11-22)

**Red** (`modelo_desde_cero.py`, 1.37 M parámetros): espectrograma log-mel de 80 bandas (ventana 25 ms, salto 10 ms,
normalizado por audio) → 2 convoluciones 3×3 de paso 2 (32 canales, BatchNorm, GELU) que reducen el tiempo a un cuadro cada
40 ms → proyección a 256 → 2 GRU bidireccionales de 192 → lineal a 28 símbolos (blank, espacio y 26 letras), pérdida CTC
y decodificación voraz. Es DeepSpeech2 (Amodei et al., 2016) en pequeño: con 4.8 min de audio, una red grande solo memoriza.
El paso 2 en el tiempo se eligió por costo (12 s por época con cuadros de 20 ms en CPU; 4 s con 40 ms), no por resultados.
El relleno de cada lote se anula tras cada convolución y la GRU recibe los largos reales (`pack_padded_sequence`): una
prueba exige que un audio dé la misma salida solo que en un lote con otro más largo.

**Procedimiento** (`train_ctc.py`): AdamW (tasa 1e-3, decaimiento 1e-2), lote 8, recorte de gradiente 5 y el aumento de
`DATASET.md`. La validación no decide nada: (1) se apartan 16 de las 80 frases de entrenamiento como **ajuste**, se entrena
con 64 hasta 150 épocas y se elige la época con menor CER de ajuste; (2) se reentrena con las 80 durante esas épocas; (3) se
evalúa una vez en las 20 de validación. Una prueba cambia los audios de validación por ruido y exige los mismos pesos.
Los hiperparámetros se fijaron antes y no se ajustaron. Unos 20 min por semilla en el equipo de la demo (solo CPU).

**Resultados** (validación, 20 frases no vistas; publicada la semilla 0, `resultados/desde_cero/`):

| | CER | WER | Intención con A-04 | Intención solo exacta | CER entrenamiento |
|---|---|---|---|---|---|
| Semilla 0 (publicada) | 0.141 | 0.467 | 0.60 (modelo y parámetros: 0.45) | 0.40 | 0.005 |
| 5 semillas: mín. / mediana / máx. | 0.137 / 0.141 / 0.215 | 0.461 / 0.467 / 0.632 | 0.45 / 0.60 / 0.75 | — | — |

- **La semilla publicada es la típica:** su CER es la mediana de las 5 (`experimento_semillas.json`). La peor (semilla 2)
  eligió solo 70 épocas: con 16 frases de ajuste el CER se estancó pronto y la elección cortó el entrenamiento. La elección
  de épocas con tan pocas frases es la parte menos estable del procedimiento.
- **Sobreajuste:** CER 0.005 en entrenamiento contra 0.14 en validación. En las curvas (`figuras/curvas.png`) la pérdida de
  entrenamiento sigue bajando (0.30 en la época 85, 0.18 en la 130) mientras la de ajuste queda en ≈ 1.0 y la de validación
  en 0.60–0.66 desde la época 85; el CER de validación solo baja de 0.16 a 0.14 en ese tramo.
- **Aciertos y fallos** (`ejemplos_val`): acierta palabras frecuentes en el entrenamiento ("jarvis", "precio", "cliente",
  "grasa corporal"; "dame el precio de la accion de amazon" sale exacta) y falla en tres patrones: (a) pierde la consonante
  inicial débil ("dime" → "ime", "quiero" → "ciero"); (b) parte o une palabras ("el riesgo" → "elriesgo", "precio de" → "preciode", "deportivo" → "de poratio");
  (c) inventa en palabras poco vistas ("churn de este" → "s troneste", "denver en enero" → "ten dena en deno").
  El CER bajo con WER alto se explica así: un solo error por palabra basta para contarla como fallida.
- **Para el asistente importa la intención:** la corrección de A-04 sube el acierto de 0.40 a 0.60, y ningún comando se
  asoció a un modelo equivocado (los fallos quedan sin comando, no en el comando erróneo).
- **Limitaciones:** un solo hablante y un micrófono con supresión de ruido; las cifras no dicen cómo le va con otra voz.
  Con 20 frases de validación, cada frase vale 0.05 de intención. Esto motiva el modelo B (preentrenado, A-03).

```
python entrenamiento_voz/train_ctc.py --modelo desde_cero                         # semilla 0: escribe resultados/ y los pesos
python entrenamiento_voz/train_ctc.py --modelo desde_cero --semillas 0 1 2 3 4    # rango: experimento_semillas.json
```

## Criterios de aceptación

- [x] ≥ 100 audios WAV 16 kHz mono con transcripción normalizada (100, 2026-11-22)
- [x] `DATASET.md` completo (revisión de las transcripciones y aumento de datos del modelo A)
- [x] `verificar_datos.py` en verde (formato, duración, partición sin frases compartidas)
- [ ] Modelo A y modelo B con curvas de pérdida y WER/CER de validación (A listo con 5 semillas; falta B)
- [ ] Ejemplos de aciertos y fallos analizados; aumento de datos y preentrenamiento justificados (A listo; falta el preentrenamiento, B)
- [ ] `TranscriptorPropio` (A-05) < 5 s para 5 s de audio en el equipo de la demo

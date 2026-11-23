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
  modelo_xlsr.py          modelo B: XLS-R 300M (revisión fija) + capa CTC nueva; congelado del Transformer al inicio (A-03)
  train_ctc.py            --modelo desde_cero|xlsr (una `Receta` por modelo); entrenar() pura + escritura aparte (A-02, A-03)
  test_ctc.py             pruebas de A y B; las de `reproduce` reentrenan (A ≈ 25 min en CPU; B ≈ 17 min, solo en la misma GPU): `pytest -m "not reproduce"`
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

## Modelo B: XLS-R 300M ajustado con CTC (A-03, 2026-11-22)

**Red** (`modelo_xlsr.py`, 315.5 M parámetros): `facebook/wav2vec2-xls-r-300m` en una revisión fija. Recibe la onda a
16 kHz, normalizada por audio. Pasa por 7 convoluciones congeladas y 24 capas Transformer, y termina en una capa lineal
**nueva** de 28 símbolos (el mismo vocabulario del modelo A), con un cuadro cada 20 ms. XLS-R se preentrenó sin
transcripciones, de forma autosupervisada, con 436 000 horas de habla en 128 idiomas (Babu et al., 2022), con el objetivo
contrastivo de wav2vec 2.0 (Baevski et al., 2020). No está ajustado para reconocer ningún idioma, así que cumple la regla de
no partir de un reconocedor de español: la capa que escribe letras se aprende aquí desde cero.

**Por qué el preentrenamiento debería ayudar:** con 4.8 min de audio, el modelo A tiene que aprender a la vez qué es un
fonema y cómo se escribe, y memoriza. XLS-R ya trae representaciones del habla aprendidas de muchas voces y micrófonos;
con datos etiquetados escasos, el ajuste solo tiene que aprender a asociarlas con letras. Baevski et al. (2020) reportan
que wav2vec 2.0 ajustado con solo 10 min de inglés etiquetado (y un modelo de lenguaje) ya da un WER utilizable.

**Procedimiento:** el mismo de A (`Receta` en `train_ctc.py`): ajuste con 16 frases para elegir las épocas, reentrenar con
80 y evaluar una vez. Cambia solo lo propio de un modelo preentrenado:
- AdamW con tasa 1e-4 sin decaimiento y calentamiento lineal de 50 pasos, hasta 100 épocas.
- Las convoluciones de entrada nunca se entrenan.
- En las 5 primeras épocas solo aprende la capa nueva: sus gradientes, al azar al principio, dañarían lo preentrenado.
  Baevski et al. (2020) tampoco actualizan el Transformer al inicio del ajuste.
- Además del aumento de onda compartido, se usa el SpecAugment interno del modelo (5 % de los cuadros tapados en tramos de
  10) y abandono 0.1, sin `layerdrop`.
- La CTC se calcula en la CPU (su gradiente en CUDA no es determinista); con `torch.use_deterministic_algorithms`, la
  prueba `reproduce` reentrena en la misma GPU y exige las mismas cifras.

Los hiperparámetros son los habituales del ajuste de XLS-R y se fijaron antes de entrenar; no se ajustaron.
Una semilla tarda unos 17 min en una NVIDIA RTX 5060 Ti de 16 GB, que llega a ocupar unos 14 GB. Con un solo proceso en la
GPU; las semillas 1 a 4 tardaron más porque compartieron la GPU con las pruebas.

**Resultados** (las mismas 20 frases de validación; publicada la semilla 0, `resultados/xlsr/`):

| | CER | WER | Intención con A-04 | Intención solo exacta | CER entrenamiento |
|---|---|---|---|---|---|
| Semilla 0 (publicada) | 0.094 | 0.461 | 0.80 (modelo y parámetros: 0.60) | 0.40 | 0.004 |
| 5 semillas: mín. / mediana / máx. | 0.032 / 0.045 / 0.094 | 0.132 / 0.211 / 0.461 | 0.80 / 0.95 / 1.00 | — | — |

**Comparación de los dos modelos** (mediana de 5 semillas, con el rango entre paréntesis):

| | Modelo A (desde cero) | Modelo B (XLS-R) |
|---|---|---|
| CER | 0.141 (0.137–0.215) | **0.045** (0.032–0.094) |
| WER | 0.467 (0.461–0.632) | **0.211** (0.132–0.461) |
| Intención con A-04 | 0.60 (0.45–0.75) | **0.95** (0.80–1.00) |
| Parámetros / equipo / tiempo por semilla | 1.37 M / CPU / ≈ 20 min | 315.5 M / GPU / ≈ 17 min |

- **El modelo B es mejor en todas las semillas:** el peor CER de B (0.094) es menor que el mejor de A (0.137), y lo mismo
  pasa con la intención (0.80 contra 0.75). En WER, la peor semilla de B empata con la mejor de A (0.461). Con 20 frases la
  diferencia no es una sola cifra afortunada: los rangos de 5 semillas no se solapan en CER.
- **La semilla publicada es la peor de las 5,** al revés que en A (allí era la mediana). No se cambia por la mejor: escoger
  la semilla con la validación sería usar la validación para decidir, y su cifra dejaría de ser una medida sin sesgo. La
  cifra típica es la mediana; la de la semilla 0 es pesimista.
- **Curvas** (`figuras/curvas.png`): en las 5 semillas hay una meseta en que el CER vale 1.0 desde la época 10 y durante
  20 a 35 épocas. Es la fase en que CTC predice solo el blank, típica del ajuste de modelos preentrenados. Le sigue un
  despegue brusco entre las épocas 45 y 70 y luego una mejora lenta. En la época 5 el CER pasa de 1 (1.50 en el ajuste de la semilla 0)
  porque la capa nueva al azar inserta símbolos.
- **Épocas en el borde:** 4 de las 5 semillas eligieron 100 épocas, el máximo, y la otra eligió 95. El CER de ajuste seguía
  bajando, así que más épocas probablemente ayudarían; no se probó, para no ajustar el procedimiento después de ver los
  resultados. Queda como limitación.
- **Sobreajuste:** CER 0.004 en entrenamiento contra 0.094 en validación (semilla 0), menos brecha que en A (0.005 contra
  0.141).
- **Aciertos y fallos** (`ejemplos_val`, semilla 0): 3 frases exactas ("quiero clasificar vino blanco", "dime el porcentaje
  de grasa corporal", "dame el precio de la accion de amazon"). El error dominante es **el espacio**:
  - une palabras: "en siete" → "enciete", "en dos" → "endos", "de un" → "deoun";
  - las parte: "la" → "l a", "que tan alto" → "queta n a lto";
  - comete errores de ortografía fonética del español: "analiza" → "analisa", "revisa" → "rebisa", "hepatitis" →
    "epatiti", "riesgo" → "rriesgo".
  
  Estos errores muestran que oye bien los sonidos. Pero un error de espacio arruina dos palabras, y eso explica que el WER
  de la semilla 0 (0.461) quede casi igual al de A con un CER de un tercio. Falla más en los nombres propios en inglés
  ("denver" → "de tde m vb", "apple" → "apol").
- **Intención:** las 4 frases que pierde la semilla 0 quedan **sin comando** (2 de churn, hepatitis y aguacate en Boston);
  ninguna se asocia a un modelo equivocado. Las otras 4 que pierden parámetros tienen el modelo correcto pero no los
  parámetros, porque las palabras unidas esconden el número de días ("endos", "enciete") o el símbolo ("apol"). Una mejora
  barata para A-04 sería tolerar esas uniones al buscar números y nombres.
- **Limitaciones:** las mismas de A (un hablante, un micrófono, 20 frases de validación, cada frase vale 0.05). Se suma que
  el modelo ocupa 1.2 GB y necesita una GPU para entrenar, aunque para transcribir basta la CPU: 0.71 s para 5 s de audio con ONNX
  Runtime, medido con la misma arquitectura en la latencia sin entrenar, porque los pesos no cambian el costo.

**Decisión:** el modelo B (semilla 0) es el que se exporta para la app en A-05. El modelo A queda como comparación y como
respaldo liviano que no necesita GPU.

**Referencias** (verificadas por búsqueda web):
- Babu, A., Wang, C., Tjandra, A., Lakhotia, K., Xu, Q., Goyal, N., Singh, K., von Platen, P., Saraf, Y., Pino, J.,
  Baevski, A., Conneau, A. y Auli, M. (2022). XLS-R: Self-supervised cross-lingual speech representation learning at scale.
  *Proc. Interspeech 2022*, 2278–2282. doi:10.21437/Interspeech.2022-143
- Baevski, A., Zhou, Y., Mohamed, A. y Auli, M. (2020). wav2vec 2.0: A framework for self-supervised learning of speech
  representations. *Advances in Neural Information Processing Systems 33* (NeurIPS 2020). Páginas por confirmar.

```
python entrenamiento_voz/train_ctc.py --modelo xlsr                         # semilla 0 (GPU): resultados/xlsr/ y salidas/modelos/xlsr.pt
python entrenamiento_voz/train_ctc.py --modelo xlsr --semillas 1 2 3 4      # rango (se juntó con la semilla 0 en experimento_semillas.json)
```

## Exportación a la app (A-05, 2026-11-23)

`exportar.py` carga `salidas/modelos/xlsr.pt` (semilla 0) y exporta a ONNX (opset 17, eje del tiempo dinámico) el modelo
con un `log_softmax` al final, porque el contrato pide log-probabilidades. El resultado pesa 1.18 GB. Después transcribe
las 20 frases de validación con ONNX Runtime en la CPU y **solo escribe los demás archivos si las 20 transcripciones son
idénticas** a las de PyTorch y el CER y el WER coinciden (0.0936 y 0.4605): así fue. `metricas.json` lleva además la huella
SHA-256 del ONNX, su tamaño y las versiones, para que el script de descarga (A-08) compruebe el archivo. El uso en la app,
la latencia y los límites están en `backend/features/asistente_voz/SPEC.md`.

```
python entrenamiento_voz/exportar.py      # escribe backend/features/asistente_voz/modelos/ctc/ (no versionado)
```

## Criterios de aceptación

- [x] ≥ 100 audios WAV 16 kHz mono con transcripción normalizada (100, 2026-11-22)
- [x] `DATASET.md` completo (revisión de las transcripciones y aumento de datos del modelo A)
- [x] `verificar_datos.py` en verde (formato, duración, partición sin frases compartidas)
- [x] Modelo A y modelo B con curvas de pérdida y WER/CER de validación (5 semillas cada uno, 2026-11-22)
- [x] Ejemplos de aciertos y fallos analizados; aumento de datos y preentrenamiento justificados (A-02 y A-03)
- [x] `TranscriptorPropio` (A-05) < 5 s para 5 s de audio en el equipo de la demo (0.49 s, 2026-11-23)

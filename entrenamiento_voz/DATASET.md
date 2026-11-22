# Conjunto de audios — comandos de JarvisTEC (plantilla)

> Llenar en la tarea A-01. Lo exige el enunciado (§3.1): fuente, licencia, procedimiento de etiquetado, número de
> ejemplos y preprocesamiento. Si hay personas, su consentimiento.

## Fuente

| Origen | Audios | Licencia | Notas |
|---|---|---|---|
| Grabaciones propias (español de Costa Rica) | _por completar_ | Propia del equipo | Con consentimiento firmado |
| _Common Voice en español (opcional, solo como apoyo)_ | _por completar_ | CC0-1.0 | Indicar versión y subconjunto |

## Hablantes y consentimiento

- Número de hablantes: _por completar_ (identificadores anónimos `h01`, `h02`…).
- Los formularios de consentimiento firmados se guardan **fuera** del repositorio.

## Frases y transcripción

- Origen de las frases: `frases.txt` (comandos de los 10 modelos de la Etapa 1 y frases libres).
- Normalización: _por completar_ (minúsculas, sin puntuación, números en palabras…).
- Revisión: _por completar_ (quién escucha y corrige cada transcripción).

## Formato y preprocesamiento

WAV PCM 16 bits, 16 kHz, mono; duración ≤ 15 s; recorte de silencios: _por completar_; aumento (solo entrenamiento):
_por completar_.

## Partición

| Partición | Audios | Hablantes | Frases distintas | Duración total |
|---|---|---|---|---|
| Entrenamiento | | | | |
| Validación | | | | |

Ninguna frase de validación aparece en el entrenamiento (lo comprueba `verificar_datos.py`).

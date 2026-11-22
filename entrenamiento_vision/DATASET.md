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

_Por completar_: detección con YuNet, recorte con 15 % de margen, tamaño final, normalización, aumento de datos
(solo en entrenamiento).

## Video de prueba

| Archivo | Duración | FPS | Persona o escena | ¿Está en el entrenamiento? |
|---|---|---|---|---|
| _por completar_ | | | | No |

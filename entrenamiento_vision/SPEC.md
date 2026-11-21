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
  capturar.py             herramienta de captura con consentimiento (V-01)
  particionar.py          manifiesto.csv con hash, persona, clase y partición (V-01)
  train.py                --arquitectura mobilenet_v3|efficientnet_b0; entrenar() pura + escritura aparte (V-02)
  exportar.py             ONNX + clases.json + preproceso.json + metricas.json (V-03)
  notebook.ipynb          versión de Colab autocontenida, como en la Etapa 1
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

## Criterios de aceptación

- [ ] ≥ 200 imágenes, ≥ 2 clases (objetivo: ~300 en 4 clases), `DATASET.md` completo
- [ ] Prueba automática: ninguna persona ni hash aparece en dos particiones
- [ ] Dos arquitecturas con la misma partición y semillas; accuracy, matriz de confusión y P/R/F1 por clase
- [ ] Estrategia de fine-tuning justificada (capas congeladas, tasa de aprendizaje, aumento)
- [ ] Exportación ONNX que carga `ClasificadorPropio` (V-05) y mismo resultado que PyTorch (tolerancia 1e-4)
- [ ] ≥ 1 video propio clasificado a ≥ 5 FPS en el equipo de la demo

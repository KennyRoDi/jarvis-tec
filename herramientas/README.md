# herramientas/ — utilidades de desarrollo (no forman parte de la API)

Se usaron para desarrollar los modelos en serie. Se ejecutan **desde la raíz del repo** salvo que se indique.

## `cerrar_modelo.py` — cierra un modelo en todos los documentos

Marca los criterios de `SPEC.md` (excepto "Aplicación"), agrega la sección "Resultado" y actualiza las tablas de estado de
`specs/modelos_spec.md`, `README.md`, `specs/alcance_spec.md` y `CLAUDE.md` (orden de desarrollo y estado).

```bash
python3 herramientas/cerrar_modelo.py . <num> <slug> <siguiente_num|-> "<resultado>" "<estado modelos_spec>" "<readme>" "<fila CLAUDE.md>"
# ejemplo: python3 herramientas/cerrar_modelo.py . 06 hepatitis 07 "texto del resultado" "Listo entrenado (falta interfaz)" "Listo F1 = 0.xx" "Listo entrenado (...); falta interfaz"
```
Revisar siempre el `git diff` después (las expresiones regulares asumen el formato actual de las tablas).

## `mutar.py` — control de mutaciones

Rompe a propósito una protección (en `train.py` o `router.py`), ejecuta las pruebas del modelo y dice si alguna falla.
Las mutaciones se listan en `mutaciones_<carpeta del modelo>.py` (ver `mutaciones_modelo_05_acv.py` como ejemplo).

```bash
cd backend && ../venv/bin/python ../herramientas/mutar.py modelo_05_acv 0 13      # mutaciones 0..12
```
Siempre restaura los archivos al terminar. Un mutante "NO DETECTADA" exige una prueba nueva o declararlo equivalente.

## `bench/medir_latencia.py` — latencia en el equipo de la demo (A-07)

Llama a los endpoints reales dentro del mismo proceso (sin servidor) con las muestras del repositorio y escribe
`bench/latencia.json`: mediana, p95, mínimo y máximo de `latencia_ms` por operación, tras descartar el calentamiento.

```bash
python herramientas/bench/medir_latencia.py --voz propio --vision propio               # 20 repeticiones + 2 de calentamiento
python herramientas/bench/medir_latencia.py --voz propio --vision propio --video mi_video.mp4   # además ≥ 5 FPS del video
```
Un proveedor sin modelo descargado (503) queda en `omitidas` con su motivo. Con `--vision azure_gemini` cada llamada
gasta cuota gratuita: usar pocas repeticiones. Cerrar otras aplicaciones pesadas antes de medir.

# JarvisTEC-Core — Memoria del proyecto (ADD)

Asistente personal de escritorio estilo "Jarvis" (Proyecto IA, I Semestre 2026, TEC San Carlos).
Este archivo es la memoria persistente de los agentes: si cambias una convención, comando o el estado
del proyecto, actualízalo aquí en el mismo commit.

## Etapa 2 (desde 2026-11-21) — leer primero

Proyecto final (II Semestre 2026): **modelos propios** de visión (transfer learning, ≥ 200 imágenes, ≥ 1 video) y de voz
(CTC, ≥ 100 audios) **reemplazan** a Azure Face + Gemini y a Azure Speech dentro del mismo asistente, y además se usan
en tareas nuevas (clasificar imágenes y video, métricas en vivo). Paper IEEE de 6–8 páginas.

- Requisitos y decisiones: `specs/etapa2/alcance_etapa2_spec.md`. Tareas, dueños y calendario: `specs/etapa2/backlog.md`.
- Contrato **v0.2** en `specs/api_rest_spec.md` (§1.3 subidas, §1.4 proveedores, endpoints nuevos en §2, §4 y §5).
- Proveedores intercambiables: `PROVEEDOR_VOZ=azure|propio|mock`, `PROVEEDOR_VISION=azure_gemini|propio|mock`
  (`asistente_voz/proveedores.py`, `vision_facial/proveedores.py`). `mock` no necesita modelos ni credenciales.
- Entrenamiento fuera de `backend/`: `entrenamiento_vision/` y `entrenamiento_voz/` (cada uno con `SPEC.md` y `DATASET.md`).
  La app solo carga archivos ONNX desde `backend/features/<feature>/modelos/` (no versionados: se publican en el Release).
- **Reparto:** krd es **Dev 1 (visión)** (decidido el 2026-11-21: visión necesita menos GPU en Colab que el CTC). El otro
  desarrollador es Dev 2 (voz e integración). **Base y V-01 a V-06 fusionados en `main` el 2026-11-21** (PR #33 y #41; #34 a #40
  quedaron fusionados sobre sus ramas base, ver "Fusionar una pila"). Herramientas y código listos, desarrollados con los
  provisionales FER-2013 (`*_fer2013_desarrollo`, no versionados; FER-2013 no se entrega):
  V-01 captura (`capturar.py`, manifiesto por persona), V-02 pipeline (`train.py`), V-03 exportación (`exportar.py`),
  V-04 comparación (`comparar.py`: justicia, McNemar, errores), V-05 inferencia (`rostros.py`: YuNet MIT versionado; ONNX
  Runtime en CPU; Pillow 13.0.0 en los dos `requirements.txt`, otra versión cambia el redimensionado), V-06 video
  (`video.py`, `medir_video.py` → `entrenamiento_vision/latencia.json`).
  **Datos de terceros (2026-11-23):** por ahora no se pueden capturar fotos de personas; las imágenes son **KDEF** (70 actores,
  pedirlo en kdef.se, no se redistribuye). `importar_kdef.py` lo copia a `datos/crudos/kdef_<sexo><número>/` con **las dos
  sesiones del actor en la misma persona** (si no, hay fuga) y lo registra en `personas.csv` sin permisos; `train.py` guarda
  `origen_datos` en `metricas.json`. Rama `feature/vision-kdef`.
  **Robustez (2026-11-23):** aumento fuerte (espejo, desplazamiento, rotación, escala, perspectiva, luz, gris, desenfoque,
  oclusión), **TTA** imagen + espejo en el entrenamiento y en la app (`tta` en `preproceso.json`, `rostros.vistas`; sin la
  clave = solo la original) y `robustez` en `metricas.json` (13 versiones fijas de la prueba con su consistencia).
  **Modelos KDEF exportados (2026-11-23, Colab T4):** EfficientNet-B0 (val 0.950, prueba F1 0.937) es el predeterminado;
  MobileNetV3-L val 0.909, prueba 0.942. Cifras en `entrenamiento_vision/SPEC.md`. Publicados en el Release
  `modelos-etapa2-v1` (`python herramientas/descargar_modelos.py --solo vision_facial`). Falta `--por-persona`, semillas y el video.
  **Falta, con KDEF (o datos propios):** importarlo; recortarlas (`recortar.py`, con el código de la app en `vision_facial/recorte.py`: el entrenamiento
  usa solo los recortes); entrenar, exportar y comparar; grabar el
  el video propio **no se hizo**: faltó implementar que el modelo detecte objetos y cuente cuántas veces aparecen en un video (2026-12-04); queda como limitación en el paper. **V-07 paneles** en `main` (PR #43; `frontend/src/paneles/PanelImagen*` y
  `PanelVideo*`); la grabación y la pestaña En vivo ya se probaron con una cámara física (2026-12-04). **V-09** en `main` (PR #44):
  secciones de visión (`docs_paper/secciones/vision_*.tex`) y diapositivas Beamer
  (`docs_paper/diapositivas/`); **las cifras nunca se escriben a mano**: `python entrenamiento_vision/paper.py` genera
  `docs_paper/generado/` desde los resultados propios (rechaza FER-2013) y marca lo que falta con `\pendiente{}`. Falta
  compilar en Overleaf (no hay LaTeX local) y regenerar y redactar la interpretación con los datos propios. Entorno de
  entrenamiento aparte: `venv-vision/` (torch CPU; el entrenamiento real va en Colab con GPU).
  **Modelo predeterminado de visión:** el de mayor F1 de **validación** entre los que no tienen `advertencia`. Con solo los
  provisionales FER-2013 no hay predeterminado: las llamadas sin `modelo` (y `/emocion` con `propio`) responden 503 y los
  paneles eligen el primero con el aviso "MODELO DE DESARROLLO". Auditoría completa del 2026-11-21: `AUDITORIA_2026-11-21.md`.
  **Correcciones de la auditoría de Dev 1 en `main` (2026-11-22):** C1 y A1 (PR #45) y el stack #50 a #56 (A2, A3, A6, A7, A11, A14,
  A15 en la CI, M1 a M8, M12 parcial, M14, M15, B11, B15). Contrato **v0.2.4**. Quedan M16 y A15 (probar en el equipo de la demo
  con Windows), M12 (depende de capturar ≥ 10 personas) y B3, B12 y B14 (baja). Convenciones nuevas: `personas.csv` lleva
  `publicar,video,figuras` (sí/no; un solo `pNN` por persona); `recortes.csv` lleva `huella` y `sha256_recorte` (cambiar
  `recorte.py`, YuNet o el margen obliga a volver a recortar); `train.py` guarda `manifiesto_sha256` y `exportar.py` no exporta
  si los datos cambiaron; la columna ms/img del paper sale de `latencia.json`. La CI tiene los jobs `vision-entrenamiento`
  (torch CPU) y `vision-windows`.
- **Fusionar una pila:** de abajo hacia arriba y cambiando cada PR a base `main` **antes** de fusionarlo, comprobando que el
  cambio se aplicó: `gh pr edit --base` falla por la API de Projects classic (2026-11-21). Mirar la base con `gh pr view N --json baseRefName`;
  la alternativa (aún sin probar) es `gh api -X PATCH repos/KennyRoDi/jarvis-tec/pulls/N -f base=main`. Al terminar, `git diff origin/main origin/<punta>` debe quedar vacío.
- Las lecciones de la Etapa 1 siguen valiendo: partición sin fuga (aquí **por persona**), selección solo con validación,
  prueba una vez, rangos con varias semillas, medir antes de afirmar.

## Reanudar el trabajo de la Etapa 1 (estado al 2026-10-15)

Los 10 modelos están terminados y fusionados en `main`. **Antes de seguir, leer este apartado y el de "Orden de desarrollo".**

**Estado de los PR:** la pila de modelos (#1 a #11, #13 y #16) se **fusionó en `main` el 2026-10-10** con commits de fusión (no squash); `main` quedó en `8e19f33` y su suite pasa
(790 pruebas sin `reproduce`; la punta de la pila pasó las 800 completas). Siguen abiertos #12 y #14, la interfaz de otro desarrollador (borradores contra `main`). **No fusionar ni subir a
`main` sin que el usuario lo pida.** Los PR nuevos se abren contra `main` y, si dependen de otro aún abierto, se apilan sobre su rama.

**Pendiente, en este orden:**
1. **Los 10 modelos están entrenados y cada uno tiene su notebook de Colab** (ya en `main`). La voz, la interfaz y el documento LaTeX ya están en `main` (punto 4).
2. **El 05 y el 06 se re-verificaron** con subagentes independientes y el PR #13 aplica sus hallazgos: cifras de estabilidad con 30 particiones
   (`experimento_particiones`; el recall de 0.64 del 05 es de los más favorables, mediana 0.48), `SPEC.md` del 06 actualizado, leyenda del donante del 06
   que ya no tranquiliza con puntajes bajos o valores fuera de rango, edad entera en `entrada_ejemplo` y límites de `Entrada` con valores literales.
3. **PR de seguimiento #10** (`feature/seguimiento-08-09-03`, base `feature/modelo-10-sp500`): lleva a los modelos 08, 09 y 03 lo aprendido
   después (`entrenar()` pura + prueba `reproduce`, `Entrada` estricta, `core.fuera_de_rango` y control de mutaciones; en el 03 se quitó
   `SVC(probability=True)`). `serie.py` (antes copiado en los modelos 01 y 10) vive ahora en `core/serie.py` (PR #16, `feature/cierre-pendientes-modelos`).
4. La voz (PR #22), la interfaz (PR #21) y el documento LaTeX (PR #24) están fusionados en `main`. La emoción (Azure Face + Gemini, PR #23) se fusionó sobre una rama ya
   fusionada y no llegó a `main`; se trajo en `fix/traer-vision-facial`. Probados con credenciales válidas la voz y la emoción, y cámara y micrófono en Windows. Pendiente: compilar el documento en Overleaf y agregar las capturas de la interfaz y del error de Azure al pedir `emotion`; ver `specs/alcance_spec.md`.

**Procedimiento por modelo** (el que se siguió en 08–05):
1. Explorar los datos: duplicados, nulos, fuga de información, si faltan valores que predicen el objetivo.
2. Si el formulario sería largo, experimento de cuántas variables hacen falta (guardarlo en `metricas.json`).
3. `train.py` con `entrenar()` pura (sin escribir en disco); `router.py` con `Entrada` estricta y avisos.
4. Pruebas: datos, entrada, modelo, la de `reproduce` y control de mutaciones (`herramientas/mutar.py`).
5. `analisis.md` con las 6 etapas y referencias **verificadas por búsqueda web**; añadirlas a `docs_latex/referencias.bib`.
6. `python3 herramientas/cerrar_modelo.py ...` (ver `herramientas/README.md`) y revisar el `git diff`.
7. Commits separados (core / modelo / docs), subagente verificador **de solo lectura** (darle la lista de mutaciones ya
   probadas para que busque otras), corregir sus hallazgos, PR apilado con la verificación descrita.

**Entorno:** `cd backend && ../venv/bin/pytest -q` (≈ 5 min; con `-m "not reproduce"` es mucho más rápido, pero **no excluir
`reproduce` en CI**). Los modelos son pequeños y entrenan en segundos localmente; los notebooks se probaron en un Colab real con `colab-mcp`.

## Arquitectura

```
PyWebView (ventana nativa)  ──►  http://127.0.0.1:8000/       interfaz web (frontend/dist o backend/ui_prueba)
                                 http://127.0.0.1:8000/api/*  FastAPI (hilo en segundo plano)
                                        └─ backend/features/<feature>/router.py  (registro automático)
```

- **SDD — contrato primero.** `specs/api_rest_spec.md` es la única fuente de verdad. Antes de codificar o
  cambiar un endpoint, se actualiza la spec (y su historial). El backend la implementa; el frontend la
  consume y la mockea en `frontend/src/api/mocks.js`.
- **FDD — rebanadas verticales.** Cada modelo de ML o servicio cognitivo es una carpeta aislada en
  `backend/features/` con sus datos, entrenamiento y `router.py`. `specs/modelos_spec.md` lista los 10 modelos.
- **ADD — agentes.** El agente escribe código funcional con pruebas, abstrae lo repetitivo en `backend/core/`
  y mantiene este archivo al día.

## Reglas estrictas

0. **Lee el `SPEC.md` de la carpeta antes de trabajar en ella** (cada feature, `core/`, `frontend/` y
   `docs_latex/` tienen uno), y marca sus criterios de aceptación al terminar. `specs/alcance_spec.md`
   relaciona cada requisito del enunciado con su carpeta: es el checklist de la entrega.

1. **No modificar `backend/main.py` para agregar rutas.** Toda feature expone `router` (un `APIRouter`) en
   `backend/features/<feature>/router.py`; `main.py` lo descubre e incluye solo. Si además exporta
   `MODELO_INFO`, queda registrada como modelo de ML (`GET /api/modelos`).
2. **Escritorio = PyWebView.** No usar Electron, Tauri, Flet, Eel ni similares. La ventana carga la UI
   desde el mismo servidor FastAPI (mismo origen, sin CORS). El frontend usa rutas relativas `/api/...`.
3. **API = FastAPI.** Respuestas JSON limpias. Los errores se lanzan con `core.errores.ApiError(status, codigo, mensaje)`
   y siempre salen con el formato `{"error": {"codigo", "mensaje", "detalle"}}` de la spec (§1.1).
4. **Proveedores de voz y visión.** Etapa 1: rostros con Azure Face, emoción con Gemini, voz con Azure AI Speech
   (siguen disponibles como `azure` / `azure_gemini`). Etapa 2: los modelos propios (`propio`) los reemplazan; no agregar
   otras APIs externas. Todo proveedor nuevo implementa la interfaz de `proveedores.py` y no cambia la forma de la respuesta.
   Credenciales solo en `backend/.env` (ver `backend/.env.example`).
5. **Paralelismo (2 devs).** No tocar archivos fuera de la feature asignada.
   - Etapa 2, Dev 1: `backend/features/vision_facial`, `entrenamiento_vision/`, `frontend/src/paneles/PanelImagen*` y `PanelVideo*`.
   - Etapa 2, Dev 2: `backend/features/asistente_voz`, `backend/features/metricas`, `entrenamiento_voz/`,
     `frontend/src/paneles/PanelAudio*` y `PanelMetricas*`, `frontend/src/App.jsx`, README.
   - Etapa 1 (referencia): Dev A en `modelo_XX_*`; Dev B en `frontend/`, voz y visión.
   - Cambios a `specs/`, `backend/core/`, `frontend/src/api/` o `main.py` se acuerdan entre ambos.

## Convenciones de código

- Idioma: español para nombres, campos JSON y mensajes; `snake_case` en Python y JSON.
- Carpeta de modelo: `modelo_XX_<slug>/` con `dataset.csv`, `train.py`, `router.py`, `analisis.md`.
  El entrenamiento genera `modelo.joblib`, `metricas.json` y `figuras/`.
- `train.py` sigue las 6 etapas de la rúbrica: Análisis, Entendimiento, Exploración, Modelo, Evaluación,
  Conclusión. Usa los helpers de `core/entrenamiento.py`. Referencia completa: `modelo_02_autos`.
- **Notebook de Colab** (extra, no reemplaza a `train.py`): cada modelo tiene `notebook.ipynb`, autocontenido (no importa del repositorio; en Colab se
  sube solo el `dataset.csv`), con la estructura de `Ejemplo_Plantilla.ipynb` (análisis del problema, hilo conductor, librerías, secciones de
  entendimiento, exploración y modelo, conclusiones), en español, **sin emojis** y con las salidas guardadas. Se genera con
  `herramientas/notebooks/modelo_XX_<slug>.py` (ver `herramientas/notebooks/README.md`); sus cifras deben coincidir con `metricas.json`. Lo vigila
  `backend/tests/test_notebooks.py`.
- `router.py` de modelo: `MODELO_INFO`, esquema `Entrada` (pydantic) y `POST /predecir` usando
  `core.modelos.predecir_con_pipeline`.
- Datos crudos grandes o compartidos en `data/`; cada feature guarda su `dataset.csv`.
- Pruebas: las transversales en `backend/tests/`; las de cada feature en su carpeta (`test_*.py`), usando
  las fixtures `cliente` y `assert_error` de `backend/conftest.py`. Todo endpoint nuevo lleva su prueba.

## Comandos

| Acción                     | Comando                                                           |
|----------------------------|-------------------------------------------------------------------|
| Instalar dependencias      | `pip install -r requirements.txt`                                 |
| App de escritorio          | `python backend/main.py`                                          |
| Solo API (desarrollo)      | `cd backend && uvicorn main:app --reload` → `/docs`               |
| Pruebas                    | `cd backend && pytest`                                            |
| Lint de Python             | `uvx ruff check backend herramientas` (reglas en `ruff.toml`; lo corre la CI) |
| Descargar modelos propios  | `python herramientas/descargar_modelos.py` (Release + SHA-256; `--generar <carpeta>` para publicar) |
| Medir latencia (paper)     | `python herramientas/bench/medir_latencia.py` → `herramientas/bench/latencia.json` |
| API sin modelos ni nube    | `PROVEEDOR_VOZ=mock PROVEEDOR_VISION=mock uvicorn main:app --reload` (desde `backend/`) |
| CI                         | `.github/workflows/ci.yml`: pytest completo, ruff, lint, vitest y build en cada PR |
| Entrenar un modelo         | `cd backend && python -m features.modelo_XX_<slug>.train`         |
| Regenerar un notebook      | `python herramientas/notebooks/modelo_XX_<slug>.py` (necesita `nbclient` e `ipykernel`) |
| Frontend (desarrollo)      | `cd frontend && npm run dev` (proxy `/api` → `:8000`)             |
| Frontend con mocks         | `cd frontend && VITE_USAR_MOCKS=true npm run dev`                 |
| Frontend para escritorio   | `cd frontend && npm run build` (PyWebView sirve `frontend/dist`)  |
| Pruebas del frontend       | `cd frontend && npm test` (vitest, lógica pura)                   |
| Frontend sin intro         | `VITE_SALTAR_INTRO=true npm run dev` (en PowerShell: `$env:VITE_SALTAR_INTRO="true"; npm run dev`) |
| Voz de JARVIS              | `VITE_VOZ="Raul"`, `VITE_VOZ_TONO=0.85`, `VITE_VOZ_VELOCIDAD=1.0` (en `frontend/.env.local`; la consola de desarrollo lista las voces) |

**Windows:** PyWebView usa Edge WebView2, no requiere nada extra. El proyecto se probó únicamente en Windows.

## Orden de desarrollo de los modelos

De menor a mayor complejidad; se trabajan en este orden y cada uno se marca al terminar su `SPEC.md`.

| Orden | Modelo | Complejidad (por qué) | Estado |
|-------|--------|------------------------|--------|
| —  | 02 autos           | Referencia: 301 filas, sin nulos | Listo |
| 1  | 08 grasa corporal  | 250 filas numéricas, sin nulos; solo excluir `Density` y 2 registros imposibles | Listo (2026-10-09) |
| 2  | 09 aguacate        | Sin nulos, pero 54 regiones, fechas y valores por defecto para usarlo con la voz | Listo (2026-10-09) |
| 3  | 03 vino            | Multiclase: agrupar `quality`, imputar 38 nulos, estratificar | Listo (2026-10-09) |
| 4  | 04 churn           | Binaria, muchas categóricas, `TotalCharges` sucia, formulario de 9 campos elegidos de 18 | Listo (2026-10-09) |
| 5  | 05 acv             | 4.9 % de positivos: métricas distintas a accuracy, umbrales, bmi faltante informativo | Listo (2026-10-09) |
| 6  | 06 hepatitis       | Multiclase muy desbalanceada, clase de 7 filas | Listo (2026-10-09) |
| 7  | 07 cirrosis        | 418 filas, 106 casi vacías, fuga de información, 4 etapas desiguales | Listo (2026-10-09) |
| 8  | 01 bitcoin         | Serie temporal: fechas, `-`, partición temporal, rezagos, predicción recursiva | Listo (2026-10-10) |
| 9  | 10 sp500           | Serie temporal multi-símbolo; interpretar el símbolo desde la voz | Listo (2026-10-10) |

**Lecciones del modelo 08 que aplican a los demás:**
- Seleccionar el algoritmo solo con validación cruzada sobre el entrenamiento y usar el conjunto de prueba una vez.
- Reportar con honestidad si el R²/F1 de prueba difiere del de validación cruzada, e investigar la causa
  (en el 08, un único registro extremo) en vez de ajustar hasta que el número guste.
- Guardar el rango de entrenamiento en el artefacto (`rango=`) y avisar en `texto` cuando se extrapola.
- El formulario usa unidades del usuario (kg, cm): convertir en `train.py`, no en el router.
- `entrada_ejemplo`: usar `X_test.iloc[[0]].to_dict("records")[0]` (conserva los enteros); con `.iloc[0]` pandas
  convierte todo a `float` y el formulario recibiría `23.0` en un campo entero.
- Las pruebas de límites deben ejercitar de verdad la línea que protegen (p. ej. afirmar que la predicción
  cruda es negativa antes de comprobar el recorte a 0); un test que pasa sin la línea es un test débil.
- Las referencias de `analisis.md` se verifican por búsqueda web (autores, páginas, DOI) antes de pasarlas a
  `docs_latex/referencias.bib`; solo entran al `.bib` las verificadas.
- Revisar la literatura del dataset: suele documentar registros erróneos conocidos (en el 08, los casos 42, 48,
  76, 96 y 182) y conviene citarlos al justificar la limpieza.
- Series de tiempo: partición temporal (no aleatoria), validación cruzada de ventana creciente con las filas de una
  misma fecha juntas, y la selección solo con el entrenamiento. Evitar mezclar `mes` con la semana ISO (se
  contradicen en año nuevo); si un transformador propio vive en el `Pipeline`, debe estar en su propio módulo.
- `HistGradientBoostingRegressor`: fijar `early_stopping=False` (con `auto` depende del tamaño de la muestra).
- **Revisar siempre `df.duplicated()` antes de dividir**: en el vino, 18 % de filas repetidas inflaban la exactitud
  ~10 puntos. Demostrarlo con un experimento en `metricas.json` en vez de solo afirmarlo.
- Clasificación: partición y validación **estratificadas**, F1 macro como criterio si hay desbalance, matriz de
  confusión con las clases en su orden natural y `texto` que avise cuando ninguna clase supera el 50 %.
- **Tamaño del artefacto**: el `.joblib` se versiona en git; mantenerlo < 5 MB (con una prueba que lo vigile) y
  documentar el compromiso entre tamaño y rendimiento cuando se reduzca un ensamble.
- **Imputación + árboles = fuga silenciosa** (modelo 05): si el valor faltante predice el objetivo, imputar con la
  mediana deja un pico que un árbol aísla y "aprende" el artefacto sin que nadie lo incluya (Random Forest con `bmi`
  imputado: AUC 0.8455; sin `bmi`: 0.8347). Comprobarlo reajustando el modelo **con y sin** la variable; si el aporte
  desaparece, excluir la variable. Los umbrales y el recall con pocos positivos dependen de la semilla: reportar el rango.
- **Medir antes de afirmar una fuga** (modelo 07): `N_Days`/`Status` son seguimiento posterior y se excluyeron por principio, pero
  agregarlos no inflaba la métrica (0.395 contra 0.398). Excluir por principio y decir lo medido; no escribir "fuga" sin evidencia.
- **Métricas ordinales** (etapas): kappa cuadrático, error medio y aciertos a ±1; la línea base "siempre la categoría central" gana en las dos
  últimas, así que no deben leerse aisladas. Probar siempre la línea base con cada métrica.
- **Pacientes incompletos**: probar entrenar solo con completos frente a añadir los incompletos imputados en los **mismos pliegues** de completos.
- **Describir los datos no es medir lo que el modelo usa** (modelo 07): las medianas por etapa mostraban bilirrubina, albúmina y signos
  "claros", pero al quitar cada variable ninguna aportaba más de 0.026 de F1. Incluir siempre un experimento "quitar cada variable"
  antes de afirmar qué señales importan.
- **Documentar la población de cada cifra** (todos los pacientes / solo los completos) y que coincida con la de las figuras; citar el recall
  por clase **en la prueba, fuera de muestra y con otras particiones** (el de la etapa 4: 0.32, 0.73 y 0.58–0.74) y decir cuál es la publicada.
- **Probar las unidades y descripciones del formulario** (una prueba por campo): se corrigieron SGOT (U/L) y plaquetas (10³/µL).
- Probar también `entender()` y `explorar()` (con `capsys` y `tmp_path`): sin pruebas, mutarlas pasa inadvertido.
- **Artefacto contra señal** (modelos 05 y 06): ante un valor faltante sospechoso, reajustar con (a) la variable quitada, (b) los vacíos
  rellenados **al azar con valores observados** y (c) solo el indicador de faltante. Si el aporte desaparece con (b), es un artefacto
  (el `bmi` del 05); si sobrevive, es señal (el ALP del 06). No concluir por analogía: el 06 lo hizo y la revisión lo corrigió.
- **`herramientas/mutar.py` restaura ambos archivos antes de cada mutación** (un fallo anterior contaminaba las mutaciones consecutivas).
- **Series de precios (modelo 01)**: comparar siempre con la **persistencia** (mañana = hoy) y con la deriva; predecir el retorno
  logarítmico (no el precio) con características solo de cierres pasados para poder encadenar la predicción recursiva; medir la
  habilidad con IC (bootstrap por bloques) y **el acierto de dirección contra "siempre sube"** (en un mercado alcista coinciden). Si ningún modelo
  supera a la persistencia, decirlo en el análisis y en el `texto` de la API, y ofrecer lo que sí funciona (el intervalo, verificando su cobertura por mitades de la prueba). Un Ridge con α
  en el borde de la rejilla se reduce a su intercepto: reportarlo.
- **Clases raras (< 30 casos) en multiclase** (modelo 06): ponderar las clases y declarar que los puntajes no son probabilidades
  calibradas; reportar IC bootstrap de la prueba y las predicciones fuera de muestra del entrenamiento (más estables por
  clase); mirar la vista binaria enfermedad/sano. Verificar si el origen de las clases es distinto (los donantes del 06 tienen ≥ 32 años).
- **`entrenar()` pura + prueba `reproduce`**: separar el entrenamiento (selección, umbral, evaluación) de la escritura
  en disco, y añadir una prueba marcada `@pytest.mark.reproduce` que lo reejecute en memoria y exija igualdad
  exacta con `metricas.json`, el umbral, el rango y las probabilidades del artefacto. Es lo que atrapa fugas y
  errores dentro del entrenamiento (en el modelo 04 sobrevivían 44 de 74 mutaciones sin ella). Excluir en
  desarrollo con `pytest -m "not reproduce"`. Lo tienen los modelos 01 a 10.
- `Entrada` estricta (`ConfigDict(extra="forbid", strict=True)`): un nombre de campo mal escrito o `"12"` por `12` no
  deben aceptarse en silencio. Con una fecha, `strict=True` rechaza hasta "2017-09-15" (pydantic valida el cuerpo en modo Python) y el modo laxo
  acepta enteros como marcas de tiempo: usar `Field(strict=False)` con un `field_validator(mode="before")` que admita solo `AAAA-MM-DD` (modelo 09).
- Un test transversal comprueba que cada comando de voz se asocia a su propio modelo (`tests/test_api.py`).
- Los textos para voz no deben contener a la vez las dos conclusiones ("riesgo alto" en un texto de riesgo bajo).
- **Elegir qué se predice** (modelo 02): si el objetivo es proporcional a una variable de entrada (reventa ≈ razón × precio de agencia), modelar la razón. Un
  árbol no extrapola en niveles (RMSE 8.98 contra 2.05 con la razón en autos más caros que los del entrenamiento; la regresión lineal con log-razón sigue
  fallando: la razón solo no basta) y baja la desviación entre pliegues de 0.89 a 0.18. **Un R² de prueba aislado es poco fiable**: el 0.962 anterior y el 0.50
  de la partición actual son los extremos del mismo bosque (mediana 0.935; el 0.50 es la peor de 100 particiones y **no** lo explican los 2 duplicados:
  atribuirlo sin medirlo fue un error que la revisión corrigió). Repetir la partición con ≥ 100 semillas antes de afirmar una brecha, y no escribir "casi
  duplica" si solo vale para la validación cruzada (1.7 a 1.9 veces) y no para las particiones de prueba (1.4 a 1.7).
- **Una cifra favorable no es la típica** (modelos 05 y 06): antes de escribir "el publicado está en el medio" o "es la más desfavorable", repetir el
  procedimiento completo con ≥ 30 semillas y guardar mínimo, mediana y máximo en `metricas.json` (`experimento_particiones`). Con 30 particiones, el recall
  de 0.64 del 05 resultó ser de los 5 mejores (mediana 0.48) y el F1 de 0.580 del 06 no era el peor (6 particiones por debajo). Probar también
  los umbrales de las leyendas del texto con filas reales de cada tramo de confianza.
- **Pruebas de límites con valores literales**: leer los límites desde `Entrada.model_fields` hace que la prueba cambie junto con el código
  (en el 08, 7 mutaciones de límites sobrevivieron así). Escribir los límites esperados en la prueba. Una prueba de "fecha laxa" debe usar un
  valor que pasaría de verdad (un entero que sea medianoche UTC y esté dentro del rango), no uno que otra regla ya rechaza.
- **Una prueba de "no usa la prueba" no puede alterar las etiquetas** si la partición es estratificada (cambia la partición): alterar las
  medidas de las filas de prueba. Y no ejecutar `pytest` en una carpeta mientras `mutar.py` la está mutando (lee el código mutado).
- `SVC(probability=...)` vale `"deprecated"` por defecto en scikit-learn 1.9: probar `hasattr(pipeline, "predict_proba")`, no el parámetro.
  Si la API devuelve probabilidades, la selección solo considera candidatos que las calculan (`elegibles()` en el 03).
- **Control de mutaciones**: al terminar las pruebas de un modelo, romper a propósito cada protección (umbral de
  aviso, límites de `Entrada`, estratificación, imputación, texto) y comprobar que alguna prueba falla. Las
  pruebas que solo leen el artefacto guardado no detectan cambios en `train.py`: añadir también pruebas
  estructurales sobre `candidatos()` / `dividir()`. Así se detectaron 8 pruebas débiles en el modelo 03.
- Para avisar de extrapolación usar `core.modelos.fuera_de_rango` y guardar `rango=` en el artefacto (la usan los modelos 02 a 08; el 09 avisa por fecha y el 01 y el 10 son series sin `rango`). La matriz de confusión se pide con `metricas_clasificacion(..., orden=...)`.
- **`cross_val_score` con etiquetas de texto**: el scorer `average_precision` falla y devuelve `nan` en silencio.
  Usar `make_scorer(average_precision_score, response_method="predict_proba", pos_label=...)` y siempre
  `error_score="raise"`.
- Desbalance: sin `class_weight` si se muestran probabilidades; elegir el umbral con
  `core.entrenamiento.umbral_optimo_f1` sobre predicciones fuera de muestra (`cross_val_predict`) del
  entrenamiento, guardarlo en el artefacto (`umbral=`) y usarlo en el router (no el 0.5 por defecto).
- Reducir variables con evidencia: comparar AUC/F1 de validación cruzada con 18 / 9 / 6 / 3 variables y guardar el
  experimento en `metricas.json`; un formulario corto vale la pena si la pérdida es menor que la desviación.
- **Pocos positivos en la prueba** (<100): acompañar las métricas con intervalos bootstrap
  (`core.entrenamiento.intervalo_bootstrap`) y ofrecer un umbral de sensibilidad (`umbral_para_recall`) además del de
  F1; con el umbral 0.5 la exactitud puede igualar la de predecir siempre "No" (ACV: 95.1 %) sin detectar a nadie.
- **Datos faltantes**: comprobar si el valor faltante predice el objetivo (en ACV, `bmi` nulo: 19.9 % contra 4.3 %); si es
  un artefacto de la recolección, imputar en el `Pipeline` y no usar un indicador que la aplicación no puede dar.
- **Higiene de pruebas**: nunca `assert ... or True` ni aserciones que no puedan fallar; si un valor válido no puede
  disparar una rama (p. ej. el aviso de rango del `bmi`), dejar esa imposibilidad como prueba explícita. Probar los
  umbrales en sus **bordes** con las filas reales más cercanas a cada lado (un umbral de 0.07 en lugar de 0.06 no se
  detecta con filas lejanas). Los mutantes equivalentes (mismo comportamiento con los datos) se declaran, no se fuerzan.
- Comprobar si el dataset es real o de ejemplo (el de churn es una muestra ficticia de IBM) y decirlo en las limitaciones.
- Cada modelo se entrega en su rama `feature/modelo-XX-slug` con PR; un subagente lo verifica de forma
  independiente (pruebas, fuga de información, métricas reproducibles, contrato, coherencia de documentos).

## Notas operativas

- **Entorno:** Python 3.12+. `kaggle` es solo una herramienta de descarga y no está en `requirements.txt`.
- **Datos:** el `dataset.csv` de cada modelo está versionado; el S&P 500 completo (`data/all_stocks_5yr.csv`)
  no. Se regeneran con `bash data/descargar_datasets.sh` (token de Kaggle en `~/.kaggle/`; en Windows, Git Bash).
  Los SPEC de cada modelo traen trampas verificadas en los datos (p. ej. `Density` en grasa corporal y
  `N_Days`/`Status` en cirrosis son fuga de información): leerlas antes de elegir variables.
- **Un modelo está terminado** solo si cumple las tres cosas de la rúbrica: entrenado y documentado
  (`analisis.md`), endpoint con prueba, y usable desde la interfaz. Ver `specs/alcance_spec.md`.
- **Credenciales:** nunca en el repo ni en el chat. `backend/.env` vive en la máquina de
  cada desarrollador. Sin ellas, voz y emoción responden 501; todo lo demás funciona.
- **Cuotas gratuitas:** Azure Face F0, Azure Speech F0 y el plan gratuito de Gemini son limitados (Gemini, por minuto y por día:
  verificar la cuota vigente en cada consola). Para no agotarlas: un frame cada 15 s (`INTERVALO_EMOCION_MS` en `frontend/src/configuracion.js`),
  llamar a Gemini solo si Azure detectó un rostro, y desarrollar la interfaz con `VITE_USAR_MOCKS=true`.
- **SDK de Azure:** `azure-cognitiveservices-vision-face` está deprecado, pero es el exigido por el equipo y
  la detección de rostros funciona con él. No intentar obtener `emotion` de Azure.
- **Git:** commits con Conventional Commits. `CONTRIBUTING.md` pide ramas `feature/...` y PR; hasta ahora
  se subió directo a `main` solo cuando el usuario lo pidió explícitamente. No subir a `main` por iniciativa propia.
- **Overleaf:** la sincronización con GitHub es de pago; el documento se sube a mano desde `docs_latex/`.
- **Licencias:** los datasets de Kaggle tienen licencias distintas (CC0, ODbL, "copyright-authors"). Revisarlas
  antes de hacer público el repositorio.

## Estado del proyecto

_Actualizar al cerrar cada tarea._ **Entrega: semana 11, tentativa** (puede moverse por un inconveniente aún no definido; no planificar con holgura).

| Componente                   | Estado                                                                 |
|------------------------------|------------------------------------------------------------------------|
| Contrato API                 | v0.2.4 (`specs/api_rest_spec.md`)                                      |
| Ventana PyWebView + FastAPI  | Listo `backend/main.py` (UI de prueba en `backend/ui_prueba/`)            |
| Cámara/micrófono en la ventana | Listo, verificado en Windows |
| Registro automático features | Listo                                                                     |
| Modelo 02 autos              | Listo entrenado (RF sobre la razón reventa/agencia; R² prueba 0.954 / CV 0.971); usable desde la interfaz |
| Modelo 08 grasa corporal     | Listo entrenado (Lasso, R² prueba 0.557 / CV 0.695); usable desde la interfaz |
| Modelo 09 aguacate           | Listo entrenado (GB, R² prueba 0.418 temporal / CV 0.509); usable desde la interfaz |
| Modelo 03 vino               | Listo entrenado (RF, F1 macro prueba 0.591 / CV 0.595); usable desde la interfaz |
| Modelo 04 churn              | Listo entrenado (RF, AUC prueba 0.840 / CV 0.845, umbral 0.35); usable desde la interfaz |
| Modelo 05 acv                | Listo entrenado (regresión logística, 4 variables sin bmi; AUC prueba 0.840 / CV 0.842, umbrales 0.11 y 0.045); usable desde la interfaz |
| Modelo 06 hepatitis          | Listo entrenado (RF, F1 macro prueba 0.580 / CV 0.635, 11 variables con ALP y sin sexo); usable desde la interfaz |
| Modelo 07 cirrosis           | Listo entrenado (RF, F1 macro prueba 0.465 / CV 0.460, solo pacientes completos); usable desde la interfaz |
| Modelo 01 bitcoin            | Listo entrenado (Ridge ≈ deriva, sin mejora demostrable sobre la persistencia; intervalo 95 % con cobertura 96–97 %); usable desde la interfaz |
| Modelo 10 sp500              | Listo entrenado (Ridge ≈ deriva compartido por 4 símbolos; su ventaja sobre la persistencia es solo la deriva); usable desde la interfaz |
| Voz a texto (Azure Speech)   | Listo REST de audio corto, `es-CR`, webm → WAV con ffmpeg (fusionado en `main`, PR #22) |
| Emociones                    | Listo Azure Face detecta el rostro y Gemini clasifica la emoción del recorte (Cloud Vision exige prepago, 2026-10-12); sin `AZURE_FACE_*` o `GEMINI_API_KEY` responde 501. Se tomó la decisión de usar una solución con Gemini; la justificación está en el documento (`docs_latex/SPEC.md`) |
| Comandos de voz → modelo     | Listo modelo, `dias_adelante`, `simbolo`, región/tipo/fecha del aguacate, tipo del vino y tono según la emoción |
| Interfaz Jarvis (React)      | Listo: HUD a pantalla completa, núcleo animado, arranque, cámara, voz, comandos y los 10 modelos usables (fusionada en `main`, PR #21). Probada con credenciales válidas y verificada en Windows (`frontend/SPEC.md`) |
| Documento LaTeX              | Listo `docs_latex/main.tex` completo y fusionado (PR #24); falta compilarlo en Overleaf y agregar las capturas |
| **Etapa 2: base funcional**  | Listo (2026-11-21): contrato v0.2, proveedores `azure`/`propio`/`mock`, endpoints nuevos con mocks, modos de la interfaz, CI. La visión propia funciona desde V-05 y V-06 (en `main`); la voz propia, desde A-05 |
| Etapa 2: datos y modelos     | En curso: ver `specs/etapa2/backlog.md` |
| Etapa 2: voz, modelo A (A-02) | Listo (2026-11-22): CNN + BiGRU con CTC, CER val 0.141 / WER 0.467 / intención 0.60 (mediana de 5 semillas; rango CER 0.137–0.215), `entrenamiento_voz/SPEC.md` |
| Etapa 2: voz, modelo B (A-03) | Listo (2026-11-22): XLS-R 300M + CTC en GPU, CER val 0.045 / WER 0.211 / intención 0.95 (mediana de 5 semillas; rango CER 0.032–0.094). La semilla 0 publicada es la peor (CER 0.094) y no se cambia por la mejor. Es el que se exporta en A-05 |
| Etapa 2: voz en la app (A-05) | Listo (2026-11-23): `PROVEEDOR_VOZ=propio` transcribe con el ONNX de XLS-R (`entrenamiento_voz/exportar.py`, mismas 20 transcripciones que PyTorch): 0.49 s para 5 s de audio en CPU. Con otra voz falla (un solo hablante). Falta publicar `modelos/ctc/` en el Release (P-01, A-08) |
| Etapa 2: Panel de Audio (A-06) | Listo (2026-11-23): grabar o cargar, texto, latencia, proveedor, intención y «enviar al asistente» (`frontend/src/paneles/PanelAudio*`). Probado con un archivo y el modelo propio, y con el micrófono en Chrome y en la ventana de Windows (2026-11-24) |
| Etapa 2: Panel de Métricas (A-07) | Listo (2026-11-23): `PanelMetricas.jsx` en vivo y `herramientas/bench/medir_latencia.py` → `latencia.json` (voz propia: 0.71 s para 5 s de audio). Falta medir visión cuando existan sus modelos (V-05, V-06) |
| Etapa 2: instalación (A-08) | Listo (2026-11-24): `herramientas/descargar_modelos.py` (Release + SHA-256, manifiesto `herramientas/modelos.json`), precarga del modelo de voz al arrancar, README para Windows y `PROVEEDOR_VOZ=propio` / `PROVEEDOR_VISION=propio` en `.env.example`. Instalación limpia probada en Windows 11 con Python 3.14 (clonar, venv, pip, 12 modelos, build): 6 min; la API transcribe y clasifica con los modelos propios sin credenciales |
| Etapa 2: plataforma (P-01)   | Listo (2026-11-23): `LICENSE` MIT (los datos y pesos de terceros conservan sus licencias), etiqueta `etapa-1` en `179de64` y Release `modelos-etapa2-v1` con el modelo de voz. El repo es **público** desde 2026-12-04 (gitleaks sin hallazgos en todo el historial; ver `DATASETS.md`): `descargar_modelos.py` baja el Release sin token |
| Etapa 2: paper (A-09)        | En curso (2026-11-23): `docs_paper/main.tex` ensambla visión (Dev 1) y voz + aplicación (Dev 2) con cifras de `entrenamiento_voz/paper.py` (nunca a mano) y referencias de voz verificadas. Compila con Tectonic. Guion de la demo con plan B en `docs_paper/guion_demo.md` y diapositivas de voz y demo listas. Visión redactada con las cifras KDEF (2026-11-24): McNemar, errores, curvas y conclusión; sin video propio (no se implementó la detección y el conteo de objetos en video), las cifras de FPS y la variación por persona salen del paper como limitación. 6 páginas. Revisado contra el enunciado (2026-11-30): autores y declaración de IA completos, «Marco teórico» y «Conclusiones y trabajos futuros» como pide el §5; compila localmente con Tectonic (`~/.local/bin/tectonic`). **El video propio no se hizo** porque faltó implementar que el modelo detecte objetos y cuente cuántas veces aparecen en un video; el paper lo declara como limitación (2026-12-04). Queda por medir la latencia por imagen en el equipo de la demo. El ensayo cronometrado y la revisión contra el §5 se dieron por hechos (2026-12-04) |

## Documentación científica

Al redactar resultados de modelos: tono académico (tercera persona, justificación formal con referencias),
en Markdown fácil de pasar a LaTeX/Overleaf, dentro del `analisis.md` de cada modelo.

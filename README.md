# JarvisTEC

Asistente personal de escritorio estilo "Jarvis" que reconoce la emoción del usuario por cámara, recibe
comandos por voz y responde consultando 10 modelos de aprendizaje automático expuestos por un API REST.

Proyecto del curso **Inteligencia Artificial** — I Semestre 2026, Ingeniería en Computación,
Instituto Tecnológico de Costa Rica, Campus Tecnológico Local San Carlos. En la **Etapa 2** (II Semestre 2026), modelos
propios de voz y de visión reemplazan a los servicios en la nube, y la interfaz suma los modos Imagen, Video, Audio y Métricas.

## Arquitectura

```
┌──────────────────────────── App de escritorio (PyWebView) ─────────────────────────────────┐
│  Interfaz web (React)  ──fetch /api/*──►  FastAPI (hilo en segundo plano, :8000)            │
│                                            ├─ features/asistente_voz  → CTC propio (ONNX)   │
│                                            │                            o Azure Speech      │
│                                            ├─ features/vision_facial  → modelos propios     │
│                                            │                            o Azure Face+Gemini │
│                                            ├─ features/metricas       → latencias medidas   │
│                                            └─ features/modelo_01 … modelo_10 (sklearn)      │
└─────────────────────────────────────────────────────────────────────────────────────────────┘
```

| Capa              | Tecnología                                                   |
|-------------------|--------------------------------------------------------------|
| Escritorio        | PyWebView                                                    |
| API REST          | FastAPI + Uvicorn                                            |
| Machine Learning  | scikit-learn, pandas, NumPy                                  |
| Voz a texto       | Modelo propio: XLS-R 300M ajustado con CTC, en ONNX Runtime (Etapa 2); Azure AI Speech (Etapa 1) |
| Emociones e imágenes | Modelos propios con transfer learning, en ONNX (Etapa 2); Azure Face + Gemini (Etapa 1) |
| Interfaz          | React (Vite)                                                 |
| Documentación     | LaTeX (Overleaf)                                             |

El proveedor de voz y el de visión se eligen en `backend/.env` (`PROVEEDOR_VOZ=propio|azure|mock`,
`PROVEEDOR_VISION=propio|azure_gemini|mock`). Con `propio` no hacen falta credenciales de nube.

El desarrollo sigue tres metodologías:

- **SDD (Spec-Driven):** [`specs/api_rest_spec.md`](specs/api_rest_spec.md) es el contrato único entre backend y frontend.
- **FDD (Feature-Driven):** cada modelo o servicio es una carpeta aislada en `backend/features/` que se
  registra sola en la API, sin editar `main.py`.
- **ADD (Agent-Driven):** [`CLAUDE.md`](CLAUDE.md) guarda reglas, comandos y estado del proyecto para los agentes de IA.

## Estructura

```
├── specs/              Contrato de la API, lista de modelos y trazabilidad del enunciado
├── backend/
│   ├── main.py         FastAPI + ventana PyWebView
│   ├── core/           Código compartido (errores, registro y carga de modelos, métricas)
│   ├── features/       Una carpeta por modelo o servicio (dataset, train.py, router.py, analisis.md)
│   ├── ui_prueba/      Página temporal mientras no existe el build de React
│   └── tests/          Pruebas del contrato (pytest)
├── frontend/           Interfaz React (cliente del API + mocks del contrato)
├── data/               Datos crudos grandes o compartidos
└── docs_latex/         Documento para Overleaf
```

## Instalación

Requisitos: **Python 3.12+** (NumPy 2.5 no corre en 3.10 ni 3.11), Node.js 20.19+ y unos 2 GB libres para los modelos.
Probado en Windows 11; PyWebView usa Edge WebView2, que ya viene con Windows.

### Windows (PowerShell), sin credenciales de nube

```powershell
# 1. Dependencias de Python
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Modelos propios (no están en git: se bajan del Release y se comprueba su SHA-256).
#    Mientras el repositorio sea privado: gh auth login (una vez) o $env:GITHUB_TOKEN
python herramientas\descargar_modelos.py

# 3. Configuración: copiar la plantilla; ya trae PROVEEDOR_VOZ=propio y PROVEEDOR_VISION=propio
Copy-Item backend\.env.example backend\.env

# 4. Interfaz
cd frontend; npm install; npm run build; cd ..

# 5. Abrir la app
python backend\main.py
```

- **Descarga de los modelos:** `descargar_modelos.py` lee `herramientas/modelos.json`, baja solo lo que falta o no
  coincide y se puede volver a correr sin riesgo. Un archivo cortado o alterado nunca queda donde la app lo cargaría.
  `--solo asistente_voz` baja solo el modelo de voz, que pesa 1.2 GB.
- **Sin los modelos** la app arranca igual: el proveedor `propio` responde 503 con un mensaje claro y el resto funciona.
- **Para usar Azure y Gemini** (Etapa 1): completar sus credenciales en `backend/.env` y elegir
  `PROVEEDOR_VOZ=azure` y `PROVEEDOR_VISION=azure_gemini`.
- **Linux o macOS:** los mismos pasos, con `source venv/bin/activate` y `cp` en lugar de `Copy-Item`.

## Uso

| Acción                     | Comando                                                       |
|----------------------------|---------------------------------------------------------------|
| Abrir la app de escritorio | `python backend/main.py`                                      |
| Solo la API (desarrollo)   | `cd backend && uvicorn main:app --reload` → http://localhost:8000/docs |
| Frontend en desarrollo     | `cd frontend && npm run dev`                                  |
| Frontend sin backend       | `cd frontend && VITE_USAR_MOCKS=true npm run dev`             |
| Build para escritorio      | `cd frontend && npm run build`                                |
| Entrenar un modelo         | `cd backend && python -m features.modelo_02_autos.train`      |
| Pruebas                    | `cd backend && pytest`                                        |
| Regenerar datasets (Kaggle) | `pip install kaggle && bash data/descargar_datasets.sh`      |
| Descargar los modelos propios | `python herramientas/descargar_modelos.py`                 |
| Medir la latencia (paper)  | `python herramientas/bench/medir_latencia.py` → `herramientas/bench/latencia.json` |
| Entrenar el modelo de voz  | Ver [`entrenamiento_voz/SPEC.md`](entrenamiento_voz/SPEC.md) (necesita GPU NVIDIA) |

### Publicar modelos nuevos en el Release (quien entrena)

```powershell
python herramientas\descargar_modelos.py --generar asistente_voz/modelos/ctc   # actualiza modelos.json e imprime el comando
gh release upload modelos-etapa2-v1 --repo KennyRoDi/jarvis-tec --clobber "<carpeta que imprime>"/*
```
Después se hace commit de `herramientas/modelos.json`. Las huellas del manifiesto deben coincidir con los archivos subidos.

## Modelos de Machine Learning

| #  | Modelo                                   | Tipo           | Estado        |
|----|------------------------------------------|----------------|---------------|
| 01 | Precio del Bitcoin                       | Regresión      | Listo, sin habilidad sobre la persistencia (honesto) |
| 02 | Precio de un automóvil                   | Regresión      | Listo, R² = 0.954 |
| 03 | Calidad del vino                         | Clasificación  | Listo, F1 = 0.59 |
| 04 | Abandono de clientes de telefonía        | Clasificación  | Listo, AUC = 0.84 |
| 05 | Riesgo de accidente cerebrovascular      | Clasificación  | Listo, AUC = 0.84 |
| 06 | Tipo de hepatitis C                      | Clasificación  | Listo, F1 macro = 0.58 |
| 07 | Etapa de cirrosis                        | Clasificación  | Listo, F1 macro = 0.47 |
| 08 | Porcentaje de grasa corporal             | Regresión      | Listo, R² = 0.56 (CV 0.70) |
| 09 | Precio del aguacate                      | Regresión      | Listo, R² = 0.42 (temporal) |
| 10 | Precio de acciones del S&P 500           | Regresión      | Listo, sin habilidad sobre la deriva (honesto) |

Fuentes de datos, variables objetivo y comandos de voz de cada modelo: [`specs/modelos_spec.md`](specs/modelos_spec.md).

## Contribuir

Cada carpeta de trabajo tiene un `SPEC.md` con su objetivo, tareas y criterios de aceptación;
[`specs/alcance_spec.md`](specs/alcance_spec.md) relaciona cada requisito del enunciado con su carpeta.

Ver [`CONTRIBUTING.md`](CONTRIBUTING.md): flujo spec → feature, ramas, Conventional Commits y pull requests.

## Licencia

El código es [MIT](LICENSE). No cubre los datos ni los modelos de terceros, que conservan las suyas:
- los datasets de Kaggle de la Etapa 1 (CC0, ODbL o "copyright-authors"; ver `specs/modelos_spec.md`);
- los pesos preentrenados de XLS-R, MobileNetV3, EfficientNet-B0 y YuNet.

Los audios y las imágenes propios de la Etapa 2 se usan con el consentimiento de las personas y no se publican.

## Versiones

- Etiqueta `etapa-1`: la entrega de la Etapa 1 (I Semestre 2026).
- Release `modelos-etapa2-v1`: los modelos propios de la Etapa 2, que baja `herramientas/descargar_modelos.py`. Mientras
  el repositorio sea privado, la descarga usa tu sesión de GitHub (`gh auth login` una vez) o un `GITHUB_TOKEN`.

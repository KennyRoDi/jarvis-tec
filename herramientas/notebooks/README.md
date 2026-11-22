# Notebooks de Colab

Cada modelo tiene un `notebook.ipynb` en su carpeta (`backend/features/modelo_XX_<slug>/`). Es un extra para quien quiera probar el modelo en
Google Colab: reproduce de forma didáctica lo que hace `train.py`, no lo reemplaza. La estructura sigue `Ejemplo_Plantilla.ipynb`.

## Cómo se usa en Colab
1. Abrir Colab y subir `notebook.ipynb` (Archivo, Subir notebook).
2. Subir `dataset.csv` de la carpeta del modelo al panel de archivos (queda en `sample_data/`), o esperar a que la celda de datos lo pida.
3. Ejecutar todo (Entorno de ejecución, Ejecutar todas). Solo usa pandas, scikit-learn, seaborn y matplotlib, que Colab ya trae.

## Cómo se regenera
```bash
pip install nbclient ipykernel      # solo para regenerar
python herramientas/notebooks/modelo_08_grasa_corporal.py
```
Los ids de las celdas son fijos y no se guardan tiempos, así que regenerar un notebook no cambia el diff si nada cambió. `nb.py` copia el `dataset.csv` a una carpeta temporal (`sample_data/`), ejecuta el notebook y guarda el resultado con las salidas.

## Reglas
- Autocontenido: no importa nada del repositorio (`core`, `features`). `backend/tests/test_notebooks.py` lo comprueba.
- Español, sin emojis, y el estilo de la plantilla: análisis del problema, hilo conductor, librerías, secciones numeradas, conclusiones.
- Las salidas guardadas se generaron con las versiones de `requirements.txt` (scikit-learn 1.9, pandas 3) y coinciden con `metricas.json`. También se comprobó que los 10 corren con scikit-learn 1.6 y pandas 2.2, parecidos a los de Colab; con esas versiones el último decimal de algunos modelos de árboles puede cambiar (en el 07, con 56 pacientes de prueba, un poco más).
- Afirmar en el texto solo lo que muestran las salidas del propio notebook.

## Prueba en Colab real (2026-10-10)
Los 10 notebooks se ejecutaron en una sesión de Google Colab (Python 3.13, scikit-learn 1.6.1, pandas 2.2.3, numpy 2.1.3) conectada con `colab-mcp`:
cada uno se descargó de su rama de GitHub junto con su `dataset.csv` (que quedó en `sample_data/`) y se corrieron todas sus celdas de código sin errores.
Las cifras coinciden con `metricas.json`, salvo el último decimal en 03, 06 y 07 (los bosques cambian un poco entre versiones de scikit-learn; en el 07, con 56 pacientes de prueba, un poco más).
Limitaciones de esa prueba: se ejecutó el código de las celdas con un script (sin las magias `%` y con el backend de gráficos `Agg`), no la interfaz del notebook, y no se probó la ruta de `files.upload()`.

## Etapa 2: notebook de visión (V-02)
`vision_v02.py` genera `entrenamiento_vision/notebook.ipynb` (transfer learning de expresiones, PyTorch). No usa `Cuaderno.guardar`:
lo ejecuta con FER-2013 enlazado en `sample_data/fer2013` y necesita el entorno `venv-vision/` (torch, nbclient, ipykernel).
Lo vigila `entrenamiento_vision/test_notebook.py` (mismos hiperparámetros que `train.py`).

# SPEC — Paper IEEE y diapositivas (Etapa 2)

> **Responsables:** Dev 1, secciones de visión y diapositivas (V-09). Dev 2, ensamblado del paper, declaración de IA
> generativa y guion de la demo (A-09). Requisitos: `specs/etapa2/alcance_etapa2_spec.md` §5.

## Estructura

```
docs_paper/
  SPEC.md                    este archivo
  main.tex                   paper IEEEtran a dos columnas, 6–8 páginas (A-09, Dev 2): resumen, introducción, trabajo
                             relacionado, visión, voz, aplicación, conclusiones, declaración de IA generativa
  vision_solo.tex            compila solo las secciones de visión, para revisarlas antes del ensamblado
  secciones/vision_datos.tex       conjunto, consentimiento, partición por persona, preprocesamiento, video
  secciones/vision_modelos.tex     MobileNetV3 y EfficientNet-B0, ajuste fino en dos fases, aumento, McNemar, ONNX
  secciones/vision_resultados.tex  tablas por clase, estabilidad por persona, errores, curvas, latencia y FPS
  secciones/voz_datos.tex          audios, normalización y partición por frase (A-09, Dev 2)
  secciones/voz_modelos.tex        CTC, modelo A desde cero, modelo B XLS-R, aumento, selección sin fuga, intención
  secciones/voz_resultados.tex     A contra B con 5 semillas, semilla publicada, curvas, aciertos y fallos, límites
  secciones/sistema.tex            arquitectura, proveedores intercambiables, ONNX en CPU, Release y latencia
  generado/                  tablas y macros de cifras (entrenamiento_vision/paper.py y entrenamiento_voz/paper.py;
                             no editar a mano)
  figuras/                   curvas, matrices y errores copiados por los mismos guiones (solo datos propios)
  diapositivas/diapositivas.tex   Beamer 16:9 para los 10 minutos; visión completa, voz y demo para Dev 2
```

La bibliografía es `docs_latex/referencias.bib` (compartida con la Etapa 1).

## Cifras: nunca a mano

`python entrenamiento_vision/paper.py` lee el manifiesto, `salidas/propio/` (V-02 y V-04) y `latencia.json` (V-06) y
reescribe `generado/` y `figuras/`. Lo que falta sale como `\pendiente{}` (en negrita: imposible de confundir con una
cifra). Rechaza cualquier resultado con `advertencia` (FER-2013), de otra fuente o de un modelo `*_desarrollo`.
`entrenamiento_vision/test_paper.py` (en la CI) lo vigila, incluida la coincidencia entre lo versionado y lo generado.

`python entrenamiento_voz/paper.py` hace lo mismo con la voz: lee `entrenamiento_voz/datos/transcripciones.csv`, `resultados/<modelo>/metricas.json` y `experimento_semillas.json` (A-02, A-03) y `herramientas/bench/latencia.json` (A-07), y escribe `generado/voz_*.tex` y `figuras/voz_curvas_*.png`. Redondea a la mitad hacia arriba sobre el decimal, como los SPEC (0.2105 → 0.211). `entrenamiento_voz/test_paper.py` exige que lo versionado coincida con lo generado.

Para usar las secciones en `main.tex`: `booktabs`, `graphicx`, `amsmath`, `cite` y `\input{generado/vision_cifras}` en el
preámbulo; luego `\input{secciones/vision_datos}`, `vision_modelos` y `vision_resultados`.

## Compilar

Overleaf (la sincronización con GitHub es de pago): subir `docs_paper/` y `docs_latex/referencias.bib` respetando las
carpetas, y elegir `main.tex` (el paper), `vision_solo.tex` o `diapositivas/diapositivas.tex` como documento principal. Local:
`cd docs_paper && latexmk -pdf main.tex` y `cd docs_paper/diapositivas && latexmk -pdf diapositivas.tex`. Sin una instalación
de LaTeX basta Tectonic (`scoop install tectonic`): `tectonic -X compile main.tex --outdir <carpeta fuera del repo>`.

## Referencias de visión

Verificadas por búsqueda web el 2026-11-21: MobileNetV3 (CVF Open Access, ICCV 2019, pp. 1314–1324), EfficientNet (PMLR
97:6105–6114), YuNet (Springer, DOI 10.1007/s11633-023-1423-y), ImageNet (IEEE Xplore, DOI 10.1109/CVPR.2009.5206848),
Yosinski et al. 2014 (NeurIPS; las páginas, de una entrada BibTeX secundaria), AdamW (ICLR 2019), McNemar 1947 (DOI
10.1007/BF02295996) y ONNX Runtime (software, sin año). No se citó PyTorch: su lista de 21 autores no se verificó.

## Criterios de aceptación (V-09)

- [x] Secciones de datos, modelos y resultados de visión con tablas por clase, FPS y latencia
- [x] Referencias verificadas por búsqueda web en `referencias.bib`
- [x] Diapositivas de visión en Beamer, con las mismas tablas que el paper
- [ ] Compiladas sin errores (no hay LaTeX en la máquina de desarrollo; falta en Overleaf)
- [ ] Cifras reales: regenerar con `paper.py` al terminar V-01 a V-06 con los datos propios y redactar los párrafos
      marcados `\pendiente{...}` (interpretación de McNemar, errores, curvas y conclusiones)

## Referencias de voz

Verificadas por búsqueda web el 2026-11-23: CTC (Graves et al., ICML 2006, pp. 369–376, DOI 10.1145/1143844.1143891),
DeepSpeech2 (PMLR 48:173–182), SpecAugment (Interspeech 2019, pp. 2613–2617, DOI 10.21437/Interspeech.2019-2680), XLS-R
(Interspeech 2022, pp. 2278–2282, DOI 10.21437/Interspeech.2022-143) y wav2vec 2.0 (NeurIPS 2020; las páginas no se
pudieron verificar y no se citan).

## Criterios de aceptación (A-09)

- [x] `main.tex` ensambla resumen, introducción, trabajo relacionado, visión, voz, aplicación, conclusiones y declaración
      de IA generativa
- [x] Secciones de voz y de la aplicación con cifras generadas (`entrenamiento_voz/paper.py`) y referencias verificadas
- [x] Compila sin errores con Tectonic (`tectonic -X compile main.tex`, 2026-11-23): 6 páginas con los huecos de visión; revisar
      el largo cuando entren sus cifras y figuras (máximo 8)
- [ ] Huecos `\pendiente{}`: nombre de Dev 1, cifras y conclusión de visión, uso de IA de la parte de visión
- [ ] Revisar contra los apartados del §5 del enunciado (el PDF no está en el repositorio)
- [x] Guion de la demo con plan B (`mock` / `azure`): `guion_demo.md` (falta el ensayo cronometrado en el equipo de la demo)

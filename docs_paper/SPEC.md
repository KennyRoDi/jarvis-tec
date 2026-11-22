# SPEC — Paper IEEE y diapositivas (Etapa 2)

> **Responsables:** Dev 1, secciones de visión y diapositivas (V-09). Dev 2, ensamblado del paper, declaración de IA
> generativa y guion de la demo (A-09). Requisitos: `specs/etapa2/alcance_etapa2_spec.md` §5.

## Estructura

```
docs_paper/
  SPEC.md                    este archivo
  main.tex                   paper IEEEtran a dos columnas, 6–8 páginas (A-09, Dev 2; aún no existe)
  vision_solo.tex            compila solo las secciones de visión, para revisarlas antes del ensamblado
  secciones/vision_datos.tex       conjunto, consentimiento, partición por persona, preprocesamiento, video
  secciones/vision_modelos.tex     MobileNetV3 y EfficientNet-B0, ajuste fino en dos fases, aumento, McNemar, ONNX
  secciones/vision_resultados.tex  tablas por clase, estabilidad por persona, errores, curvas, latencia y FPS
  generado/                  tablas y macros de cifras (entrenamiento_vision/paper.py; no editar a mano)
  figuras/                   curvas, matrices y errores copiados por el mismo guion (solo datos propios)
  diapositivas/diapositivas.tex   Beamer 16:9 para los 10 minutos; visión completa, voz y demo para Dev 2
```

La bibliografía es `docs_latex/referencias.bib` (compartida con la Etapa 1).

## Cifras: nunca a mano

`python entrenamiento_vision/paper.py` lee el manifiesto, `salidas/propio/` (V-02 y V-04) y `latencia.json` (V-06) y
reescribe `generado/` y `figuras/`. Lo que falta sale como `\pendiente{}` (en negrita: imposible de confundir con una
cifra). Rechaza cualquier resultado con `advertencia` (FER-2013), de otra fuente o de un modelo `*_desarrollo`.
`entrenamiento_vision/test_paper.py` (en la CI) lo vigila, incluida la coincidencia entre lo versionado y lo generado.

Para usar las secciones en `main.tex`: `booktabs`, `graphicx`, `amsmath`, `cite` y `\input{generado/vision_cifras}` en el
preámbulo; luego `\input{secciones/vision_datos}`, `vision_modelos` y `vision_resultados`.

## Compilar

Overleaf (la sincronización con GitHub es de pago): subir `docs_paper/` y `docs_latex/referencias.bib` respetando las
carpetas, y elegir `vision_solo.tex` o `diapositivas/diapositivas.tex` como documento principal. Local:
`cd docs_paper && latexmk -pdf vision_solo.tex` y `cd docs_paper/diapositivas && latexmk -pdf diapositivas.tex`.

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

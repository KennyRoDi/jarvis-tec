# Consentimiento informado — conjunto de expresiones faciales (plantilla)

> Imprimir, firmar y guardar **fuera del repositorio**. En el repositorio solo se registra el identificador anónimo
> y la fecha en `datos/personas.csv`, con una columna `si`/`no` por cada casilla de abajo (salvo la primera, que
> es la condición para capturar): `persona,fecha_consentimiento,publicar,video,figuras`, p. ej. `p01,2026-11-24,si,no,si`.
> Una casilla en blanco cuenta como **no**. `comparar.py` solo muestra en `errores.png` (la figura del artículo) a
> quienes tienen `figuras=si`; el video de prueba y las fotos del Release solo pueden ser de quienes tienen `video=si`
> y `publicar=si`. Los videos (`*.mp4`, `*.webm`, `*.mov`) nunca se versionan.
> **Un solo identificador por persona:** si alguien vuelve otra sesión, se reutiliza su `pNN`. `particionar.py` falla
> si un identificador se repite en `personas.csv` o si el manifiesto tiene a alguien sin consentimiento registrado.

**Proyecto:** JarvisTEC, curso de Inteligencia Artificial, II Semestre 2026, TEC San Carlos.

**Qué se recoge:** fotografías de mi rostro tomadas con una webcam mientras hago cuatro expresiones (felicidad,
tristeza, sorpresa y neutral) y, si acepto abajo, un video corto de prueba.

**Para qué:** entrenar y evaluar modelos de clasificación de expresiones para un proyecto académico, y mostrarlos en
la presentación y en el artículo del curso.

**Cómo se guardan:** las imágenes se identifican con un código anónimo (no con mi nombre). Se publicarán con el
repositorio del proyecto como parte del conjunto de datos del curso.

**Mis derechos:** participar es voluntario. Puedo retirar mi consentimiento en cualquier momento antes de la entrega
final, y mis imágenes se eliminarán del conjunto y del repositorio.

| Acepto | Sí | No |
|---|---|---|
| Fotografías para entrenar y evaluar los modelos | ☐ | ☐ |
| Publicación de las fotografías con el repositorio del curso | ☐ | ☐ |
| Video corto de prueba (puede mostrarse en la presentación) | ☐ | ☐ |
| Aparecer en figuras del artículo | ☐ | ☐ |

Código asignado: `p__` · Nombre: __________________ · Firma: __________________ · Fecha: ____ / ____ / ______

# Modelo 02 · Predicción del precio de un automóvil usado

<!-- Notas para LaTeX: cada sección corresponde a un criterio de la rúbrica. Las figuras están en
     figuras/*.png y las métricas exactas en metricas.json (se regeneran con train.py). Las referencias
     [Clave] están en docs_latex/referencias.bib. -->

## 1. Análisis del problema (0.5 pts)

Se plantea estimar el precio de reventa de un automóvil usado a partir de siete datos que su dueño conoce: año de fabricación, precio de agencia
actual de ese modelo, kilometraje, combustible, tipo de vendedor, transmisión y número de dueños anteriores. Es un problema de **regresión
supervisada** cuya variable objetivo es `Selling_Price`, en *lakhs* de rupias indias (1 lakh = 100 000 INR). Tiene una dificultad particular: hay
solo 299 autos distintos, y los precios van de 0.1 a 35 lakhs, con unos pocos autos muy caros que dominan los errores en términos absolutos.

El asistente JarvisTEC usa este modelo para responder a "¿cuánto vale mi carro?": el comando abre el formulario con los siete datos.

## 2. Entendimiento de los datos (0.5 pts)

El conjunto [CarDekho2018autos] contiene 301 autos y 9 columnas, sin valores nulos. Es una muestra pequeña de un solo mercado (India).

| Variable        | Tipo        | Descripción                                   |
|-----------------|-------------|-----------------------------------------------|
| `Car_Name`      | texto       | **Excluida**: unos 100 nombres distintos en 301 filas, no generaliza |
| `Year`          | numérica    | Año de fabricación (2003–2018)                |
| `Selling_Price` | objetivo    | Precio de venta (lakhs): mediana 3.5, media 4.6, máximo 35 |
| `Present_Price` | numérica    | Precio de agencia actual (lakhs): mediana 6.1, máximo 92.6 |
| `Kms_Driven`    | numérica    | Kilometraje (500 a 500 000 km)                |
| `Owner`         | numérica    | Dueños anteriores: 288 autos con 0, 10 con 1 y **uno con 3** |
| `Fuel_Type`     | categórica  | Petrol (239), Diesel (58) y **CNG (solo 2)**   |
| `Seller_Type`   | categórica  | Dealer (193), Individual (106)                |
| `Transmission`  | categórica  | Manual (260), Automatic (39)                  |

**Filas duplicadas.** Hay **2 autos repetidos exactamente**. Se descartan antes de dividir, para que una copia no caiga en el entrenamiento y la otra en la
prueba; quedan **299 autos** (el efecto es pequeño con solo 2 filas, pero es la regla del proyecto y no cuesta nada).

**Categorías con casi ningún ejemplo.** El gas natural (2 autos) y los autos con tres dueños (1 auto) no permiten aprender nada fiable; la API acepta esos valores,
pero **avisa** que la estimación es poco confiable.

**Una regularidad clave.** La razón entre el precio de reventa y el de agencia **nunca supera 1** en los datos: va de 0.11 a 0.99 con mediana 0.65, y
depende sobre todo de la antigüedad (la mediana es de 0.22 en los autos de 2003 y de 0.91 en los de 2017). Esto sugiere modelar la razón y no el precio (sección 4).

## 3. Exploración de los datos (0.5 pts)

- `figuras/distribucion_objetivo.png`: el precio de venta tiene asimetría positiva marcada (2.5): la mayoría de los autos cuesta poco y unos pocos llegan a precios muy altos.
- `figuras/correlacion.png`: `present_price` es, con mucha ventaja, la variable más asociada al precio (r = 0.88). El año tiene r = 0.23, el kilometraje 0.03 y los dueños −0.09. El kilometraje
  casi no se asocia al precio por sí solo porque está mezclado con la antigüedad (correlación de −0.53 con el año).
- `figuras/present_vs_selling.png`: la relación es aproximadamente lineal, pero con mucha más dispersión en los autos caros. Los diésel tienen una mediana de reventa de 7.6 lakhs y los de gasolina de 2.65, porque
  también son modelos con precio de agencia más alto (10.4 frente a 4.6 de mediana).
- `figuras/razon_por_anio.png`: **la razón de reventa sube con el año desde 2008** (mediana de 0.27 en 2008, 0.49 en 2012, 0.72 en 2015 y 0.91 en 2017; antes de 2008 hay 1 a 4 autos por año y no es monótona). Casi no depende del combustible, la transmisión ni el tipo de vendedor
  (medianas de 0.62 a 0.67, salvo el gas natural con solo 2 autos).
- **Valores extremos.** Un auto tiene precio de agencia de 92.6 lakhs (un Land Cruiser) y 9 superan los 30 lakhs; 2 tienen más de 200 000 km (uno de ellos, con 500 000 km, es un scooter de 0.52 lakhs de agencia). Son valores posibles y se conservaron, pero
  son los que ponen a prueba a un modelo que no extrapola (sección 5).

## 4. Modelo (2 pts)

**Partición.** 80 % para entrenamiento (239 autos) y 20 % para prueba (60), con `random_state = 42`. Con tan pocos datos la selección se hace **solo con el entrenamiento**, mediante validación cruzada repetida
(5 particiones × 3 repeticiones) y el RMSE en lakhs; la prueba se usa una sola vez [Pedregosa2011].

**Candidatos.** Cada uno es un `Pipeline` que estandariza las numéricas y codifica con *one-hot* las categóricas, de modo que la API aplica exactamente el mismo tratamiento. Hay dos líneas base (que no pueden ser elegidas) y seis modelos:

| Candidato                           | Qué predice                                                                                  |
|-------------------------------------|----------------------------------------------------------------------------------------------|
| Precio medio (línea base)           | El precio medio del entrenamiento                                                            |
| Regla de depreciación (línea base)  | Precio de agencia × la razón mediana del entrenamiento (0.65): la regla "vale dos tercios"   |
| Regresión lineal                    | El precio, con un modelo lineal                                                              |
| Random Forest                       | El precio, con 200 árboles [Breiman2001]                                                     |
| Gradient Boosting                   | El precio, con el ensamble secuencial de histogramas [Friedman2001]                          |
| Random Forest (razón)               | **La razón reventa / agencia**; el precio es la razón por el precio de agencia               |
| Gradient Boosting (razón)           | Ídem con boosting                                                                            |
| Regresión lineal (log-razón)        | El logaritmo de la razón; el precio nunca es negativo                                        |

**Por qué la razón.** Un árbol de decisión es constante por tramos [Hastie2009]: nunca predice por encima del mayor precio que vio. Pero el precio de agencia crece sin límite en el uso real (hay autos de 90 lakhs).
La razón, en cambio, es una cantidad acotada (de 0.11 a 0.99 en los datos) y mucho menos dependiente de la escala: su mediana es de 0.66 en los autos de hasta 15 lakhs de agencia y de 0.48 en los más caros, es decir, no es constante pero varía poco frente a los precios. La reventa se obtiene multiplicándola por el precio de agencia. Este cambio no es un ajuste ad hoc de hiperparámetros:
cambia la **pregunta** que aprende el modelo, y se evaluó con la misma validación cruzada que los demás.

**Reentrenamiento final.** Las métricas son las de la partición 80/20, pero con solo 299 autos el modelo que sirve la API se **reentrena con todos** para aprovecharlos.

## 5. Evaluación (1 pt)

**Validación cruzada en el entrenamiento** (RMSE en lakhs, media ± desviación entre pliegues, y R²):

| Modelo                               | RMSE            | R²    |
|--------------------------------------|-----------------|-------|
| Precio medio (línea base)            | 4.89 ± 0.84     | −0.01 |
| Regla de depreciación (línea base)   | 2.36 ± 0.86     | 0.754 |
| Regresión lineal                     | 1.73 ± 0.40     | 0.872 |
| Random Forest                        | 1.51 ± 0.89     | 0.892 |
| Gradient Boosting                    | 2.13 ± 0.86     | 0.807 |
| **Random Forest (razón)**            | **0.79 ± 0.18** | 0.971 |
| Gradient Boosting (razón)            | 0.82 ± 0.17     | 0.970 |
| Regresión lineal (log-razón)         | 1.16 ± 0.75     | 0.937 |

Modelar la razón **reduce a casi la mitad el error de validación cruzada** del bosque en niveles (0.79 frente a 1.51, 1.9 veces menos) y **estabiliza** el resultado: la desviación entre pliegues baja de 0.89 a 0.18, porque en niveles el error depende de
que un auto muy caro caiga en el pliegue de validación. Los dos modelos de razón con árboles (0.79 y 0.82) no se distinguen entre sí; se eligió el Random Forest por tener el menor valor, pero con otras semillas de la validación cruzada Gradient Boosting gana a veces: es un empate.

**Conjunto de prueba (60 autos):**

| Modelo                              | R²     | MAE (lakhs) | RMSE (lakhs) |
|-------------------------------------|--------|-------------|--------------|
| Precio medio (línea base)           | −0.000 | 3.33        | 5.08         |
| Regla de depreciación (línea base)  | 0.554  | 1.81        | 3.39         |
| Regresión lineal                    | 0.753  | 1.47        | 2.52         |
| Random Forest en niveles            | 0.501  | 1.50        | 3.59         |
| Gradient Boosting en niveles        | 0.695  | 1.38        | 2.81         |
| **Random Forest (razón), elegido**  | **0.954** | **0.70** | **1.09**   |
| Gradient Boosting (razón)           | 0.965  | 0.59        | 0.95         |
| Regresión lineal (log-razón)        | 0.963  | 0.60        | 0.97         |

El modelo elegido **no es el mejor de la prueba**: Gradient Boosting y la regresión log-razón sacan un poco más. Pero la selección se hizo con la validación cruzada del entrenamiento, no con la prueba, y las diferencias entre los tres modelos de razón
están dentro del ruido de 60 autos. Con intervalos de confianza del 95 % por bootstrap, el elegido tiene RMSE 0.79 a 1.34, MAE 0.50 a 0.91 y R² 0.87 a 0.98; solo uno de los 60 autos supera los 15 lakhs de reventa.
En `figuras/real_vs_predicho.png` los autos de 8 a 13 lakhs quedan casi todos por debajo de la diagonal (7 de 10): el modelo los subestima algo, en parte por la regresión a la media.

**Robustez a la partición.** Un solo R² de prueba con 299 autos es poco fiable, y el de la semilla 42 lo muestra. Se repitió la partición 80/20 con 100 semillas, con la misma prueba para el bosque en niveles y el de razón:

| Modelo                  | R² medio | R² mediana | R² mínimo | Semillas con R² < 0.8 | RMSE medio |
|-------------------------|----------|------------|-----------|------------------------|------------|
| Random Forest (niveles) | 0.915    | 0.935      | **0.501** | 5 de 100               | 1.35       |
| Random Forest (razón)   | 0.969    | 0.972      | 0.915     | 0 de 100               | 0.81       |

El 0.50 del bosque en niveles con la semilla 42 es **la peor de las 100 particiones**, no lo típico, y los duplicados no lo explican (quitarlos no empeora nada). La razón gana en 87 de las 100 particiones y, además, casi no oscila. Conclusión honesta: la ventaja de la razón sobre los niveles
es real y robusta (entre 1.7 y 1.9 veces en la validación cruzada según la semilla, y 1.7 veces en el RMSE medio de las particiones de prueba), pero **no** es de "0.96 contra 0.50".

**La primera versión de este modelo** publicaba un R² de prueba de 0.962 con el bosque en niveles. Con la partición actual (sin duplicados, misma semilla) ese mismo bosque saca 0.50, el peor caso del experimento anterior: el R² de una sola prueba dependía de qué autos caían en ella. Por eso se reemplazó por una comparación de todos los candidatos con la misma
validación cruzada repetida y por esta tabla de robustez.

**Experimento de extrapolación.** Se entrenó solo con los 271 autos de precio de agencia menor o igual a 15 lakhs y se probó con los 28 más caros:

| Modelo                         | RMSE (lakhs) | Sesgo (predicho − real) |
|--------------------------------|--------------|--------------------------|
| Regresión lineal               | 6.01         | +2.17                    |
| Random Forest (niveles)        | 8.98         | −5.80                    |
| Gradient Boosting (niveles)    | 9.50         | −6.46                    |
| Random Forest (razón)          | 2.05         | +0.30                    |
| Gradient Boosting (razón)      | 1.92         | +0.77                    |
| Regresión lineal (log-razón)   | 5.35         | −2.04                    |

Los árboles en niveles **subestiman en promedio 6 lakhs** a los autos caros porque no pueden predecir más allá de lo que vieron; los de razón casi no tienen sesgo. Pero la razón sola no basta: la regresión lineal con log-razón sigue extrapolando mal. Es una propiedad de combinar
la razón con un ensamble de árboles, y es la que permite que la API estime un auto de 90 lakhs de agencia con sentido (y no más de 35 lakhs, el máximo que vio el entrenamiento).

**Qué variables pesan.** Se midió el RMSE de validación cruzada del modelo de razón quitando una variable a la vez (el precio de agencia no se puede quitar: es la base de la razón). Sin el año el error pasa de 0.79 a 1.54; sin el combustible, a 0.87; sin el kilometraje, los dueños, el vendedor o la transmisión
casi no cambia (0.78 a 0.79). El año explica casi toda la depreciación; el combustible aporta algo, y las demás variables casi nada medible.

## 6. Conclusión (0.5 pts)

Con siete datos básicos del auto se puede estimar su precio de reventa con un error medio de unos 0.7 lakhs (alrededor de 70 000 rupias) y un R² de validación cruzada de 0.97, frente a un error de 3.3 lakhs al predecir el precio medio y de 1.8 al aplicar la regla "vale dos tercios".
El precio de agencia es la base y el año explica casi toda la depreciación.

El hallazgo principal es de modelado: **cambiar el objetivo de precio a razón** (reventa / agencia) reduce el error de validación cruzada a casi la mitad, hace el resultado mucho más estable entre particiones y, combinado con un ensamble de árboles, permite estimar autos más caros que cualquiera del
entrenamiento. El hallazgo metodológico es que un R² de prueba aislado es poco fiable con 299 autos: el 0.962 publicado antes y el 0.50 de la partición actual del mismo modelo son los dos extremos de lo que ese bosque puede dar según qué autos caigan en la prueba.

**Limitaciones.** (1) Son 299 autos de un solo mercado (India, 2003 a 2018): no sirve para otros países ni para autos nuevos o eléctricos. (2) Los autos de gas natural (2) y con tres dueños (1) casi no tienen ejemplos: la API avisa que la
estimación es poco confiable. (3) La API avisa también cuando el año, el kilometraje o el precio de agencia están fuera del rango del entrenamiento. (4) Con 60 autos de prueba, y solo uno de más de 15 lakhs, las métricas son ruidosas: los intervalos
son amplios y las diferencias entre los tres modelos de razón no son concluyentes. (5) El precio de agencia "actual" lo da el usuario y no se verifica. (6) El modelo subestima algo los autos de 8 a 13 lakhs. (7) Por construcción el precio estimado **nunca supera al de agencia** y la razón aprendida rara vez baja de 0.1: un auto
de 1990 con un millón de kilómetros se valora en alrededor del 20 % de su precio de agencia; esos casos están fuera de lo visto y la API lo avisa. Por eso el precio de agencia mínimo permitido es 0.1 lakhs.

## Referencias (en `docs_latex/referencias.bib`)

- **[CarDekho2018autos]** Conjunto de datos *car data.csv* (autos usados de CarDekho; en Kaggle, dentro del dataset *Vehicle dataset from CarDekho* del usuario nehalbirla). Copia en GitHub: https://raw.githubusercontent.com/amankharwal/Website-data/master/car%20data.csv *(autor y año no confirmados: no se pudo consultar la ficha de Kaggle)*
- **[Breiman2001]** Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- **[Friedman2001]** Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
- **[Hastie2009]** Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2.ª ed.). Springer. https://doi.org/10.1007/978-0-387-84858-7
- **[Pedregosa2011]** Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

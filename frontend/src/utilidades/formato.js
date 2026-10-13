// Formato de valores para mostrar en la interfaz. Funciones puras.

const dosDigitos = (numero) => String(numero).padStart(2, '0')

/** Hora local en formato HH:MM:SS. */
export function formatearHora(fecha) {
  return [fecha.getHours(), fecha.getMinutes(), fecha.getSeconds()].map(dosDigitos).join(':')
}

/** Número de modelo a partir de su id: "modelo_02_autos" → "02". */
export function numeroModelo(id) {
  const coincidencia = /^modelo_(\d+)/.exec(id ?? '')
  return coincidencia ? dosDigitos(Number(coincidencia[1])) : '--'
}

const ETIQUETA_TIPO = { regresion: 'REGRESIÓN', clasificacion: 'CLASIFICACIÓN', recomendacion: 'RECOMENDACIÓN' }

/** Tipo de modelo de la API para mostrar: "regresion" → "REGRESIÓN". */
export const etiquetaTipo = (tipo) => ETIQUETA_TIPO[tipo] ?? String(tipo ?? '').toUpperCase()

/** Claves fijas de `puntajes` en POST /api/vision/emocion (specs/api_rest_spec.md §5), en el orden del diseño. */
export const EMOCIONES = ['felicidad', 'tristeza', 'enojo', 'sorpresa', 'miedo', 'desprecio', 'disgusto', 'neutral']

// Métricas que se muestran en la tarjeta, en orden de preferencia, con su nombre corto.
const METRICAS_CONOCIDAS = [
  ['r2', 'R²'],
  ['mae', 'MAE'],
  ['rmse', 'RMSE'],
  ['accuracy', 'ACC'],
  ['f1_macro', 'F1'],
  ['roc_auc', 'AUC'],
  ['f1', 'F1'],
  ['auc', 'AUC'],
  ['mape_pct', 'MAPE %'],
  ['kappa_cuadratico', 'κ'],
]
// Bloques anidados que no son el modelo evaluado (líneas base y comparaciones).
const BLOQUES_IGNORADOS = /base|persistencia|deriva|siempre|comparacion|ic95|por_clase/i
const MAXIMO_METRICAS = 3

const metricasDe = (objeto) =>
  METRICAS_CONOCIDAS.filter(([clave]) => typeof objeto[clave] === 'number').map(([clave, etiqueta]) => ({
    clave,
    etiqueta,
    valor: objeto[clave],
  }))

/**
 * Hasta 3 métricas para la tarjeta de un modelo a partir de `metricas` de /info, cuya forma varía por modelo.
 * Busca primero en el primer nivel y, si no hay, en anchura por los bloques anidados (p. ej.
 * `horizontes.1.modelo` en las series de tiempo), saltando líneas base y comparaciones.
 */
export function metricasPrincipales(metricas) {
  if (!metricas || typeof metricas !== 'object') return []
  const cola = [metricas]
  while (cola.length) {
    const actual = cola.shift()
    const encontradas = metricasDe(actual)
    if (encontradas.length) return encontradas.slice(0, MAXIMO_METRICAS)
    for (const [clave, valor] of Object.entries(actual)) {
      if (valor && typeof valor === 'object' && !Array.isArray(valor) && !BLOQUES_IGNORADOS.test(clave)) cola.push(valor)
    }
  }
  return []
}

/** Métrica con 3 cifras significativas: 0.9542 → "0.954", 68.0113 → "68". */
export const formatearMetrica = (valor) => String(Number(valor.toPrecision(3)))

const ESPACIO_FINO = String.fromCharCode(0x202f)
/** Número para leer como en los textos de la API: punto decimal, espacio de miles y hasta 2 decimales. */
export const formatearNumero = (valor) =>
  valor.toLocaleString('en-US', { maximumFractionDigits: 2 }).replaceAll(',', ESPACIO_FINO)

/** Probabilidad 0–1 como porcentaje entero. */
export const porcentaje = (valor) => Math.round(valor * 100)

/** Resultado corto de una predicción para el historial y la respuesta (SPEC §8). */
export function resultadoCorto({ prediccion, unidad, probabilidades }) {
  if (Array.isArray(prediccion)) return prediccion.slice(0, 3).join(', ')
  if (probabilidades) {
    const probabilidad = probabilidades[String(prediccion)]
    return probabilidad == null ? String(prediccion) : `${prediccion} · ${porcentaje(probabilidad)} %`
  }
  if (typeof prediccion === 'number') return [formatearNumero(prediccion), unidad].filter(Boolean).join(' ')
  return String(prediccion)
}

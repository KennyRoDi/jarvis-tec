// Formato de valores para mostrar en la interfaz. Funciones puras.

const dosDigitos = (n) => String(n).padStart(2, '0')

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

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

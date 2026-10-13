// Audio para Azure Speech (SPEC §4, grabadora): remuestreo a 16 kHz y encabezado WAV PCM de 16 bits, mono.
// Puro: trabaja con Float32Array (muestras en −1…1, como las entrega Web Audio).

export const FRECUENCIA_WAV = 16000

/** Une los bloques de muestras que llegan del micrófono en un solo Float32Array. */
export function unirBloques(bloques) {
  const total = bloques.reduce((suma, bloque) => suma + bloque.length, 0)
  const salida = new Float32Array(total)
  let posicion = 0
  for (const bloque of bloques) {
    salida.set(bloque, posicion)
    posicion += bloque.length
  }
  return salida
}

/**
 * Cambia la frecuencia de muestreo. Al bajar, cada muestra de salida es el promedio de las de entrada que caen en
 * su intervalo (filtro paso bajo simple que evita el aliasing más grueso); al subir, interpolación lineal.
 */
export function remuestrear(muestras, origen, destino = FRECUENCIA_WAV) {
  if (origen === destino) return Float32Array.from(muestras)
  const razon = origen / destino
  const largo = Math.floor(muestras.length / razon)
  const salida = new Float32Array(largo)
  for (let indice = 0; indice < largo; indice++) {
    if (razon > 1) {
      const desde = Math.floor(indice * razon)
      const hasta = Math.min(muestras.length, Math.floor((indice + 1) * razon))
      let suma = 0
      for (let posicion = desde; posicion < hasta; posicion++) suma += muestras[posicion]
      salida[indice] = suma / Math.max(1, hasta - desde)
    } else {
      const posicion = indice * razon
      const base = Math.floor(posicion)
      const siguiente = Math.min(base + 1, muestras.length - 1)
      salida[indice] = muestras[base] + (muestras[siguiente] - muestras[base]) * (posicion - base)
    }
  }
  return salida
}

const escribirTexto = (vista, desde, texto) => [...texto].forEach((letra, indice) => vista.setUint8(desde + indice, letra.charCodeAt(0)))

/** WAV PCM 16 bits mono (little endian) a partir de muestras en −1…1. Devuelve un ArrayBuffer. */
export function codificarWav(muestras, frecuencia = FRECUENCIA_WAV) {
  const bytesDatos = muestras.length * 2
  const buffer = new ArrayBuffer(44 + bytesDatos)
  const vista = new DataView(buffer)
  escribirTexto(vista, 0, 'RIFF')
  vista.setUint32(4, 36 + bytesDatos, true)
  escribirTexto(vista, 8, 'WAVE')
  escribirTexto(vista, 12, 'fmt ')
  vista.setUint32(16, 16, true) // tamaño del bloque fmt
  vista.setUint16(20, 1, true) // PCM
  vista.setUint16(22, 1, true) // mono
  vista.setUint32(24, frecuencia, true)
  vista.setUint32(28, frecuencia * 2, true) // bytes por segundo
  vista.setUint16(32, 2, true) // bytes por muestra
  vista.setUint16(34, 16, true) // bits por muestra
  escribirTexto(vista, 36, 'data')
  vista.setUint32(40, bytesDatos, true)
  muestras.forEach((muestra, indice) => {
    const acotada = Math.max(-1, Math.min(1, muestra))
    vista.setInt16(44 + indice * 2, acotada < 0 ? acotada * 0x8000 : acotada * 0x7fff, true)
  })
  return buffer
}

/** Duración en ms de `cantidadMuestras` muestras a `frecuencia`. */
export const duracionMs = (cantidadMuestras, frecuencia) => (cantidadMuestras / frecuencia) * 1000

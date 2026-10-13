// Sugerencias de «PRUEBA CON» para un comando no reconocido (SPEC §6): salen de los `comandos` de los modelos
// entrenados (GET /api/modelos), nunca de un texto fijo. Puro.

export const PALABRA_ACTIVACION = 'JarvisTEC'

/**
 * `cantidad` sugerencias de modelos entrenados distintos, empezando por el modelo número `desde` (para que no
 * sean siempre las mismas). Cada una es «JarvisTEC <primer comando del modelo>».
 */
export function sugerenciasDeComandos(modelos, { cantidad = 2, desde = 0 } = {}) {
  const candidatos = (modelos ?? []).filter((modelo) => modelo.entrenado && modelo.comandos?.length)
  if (!candidatos.length) return []
  const total = Math.min(cantidad, candidatos.length)
  return Array.from({ length: total }, (_, indice) => {
    const modelo = candidatos[(desde + indice) % candidatos.length]
    return `${PALABRA_ACTIVACION} ${modelo.comandos[0]}`
  })
}

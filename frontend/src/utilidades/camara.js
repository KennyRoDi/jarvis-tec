// Geometría de la cámara (SPEC §8, flujo 1): rostro principal y recuadro sobre el video mostrado. Puro.

/** El rostro de mayor área (el más cercano a la cámara), o null si no hay. */
export function rostroPrincipal(rostros) {
  if (!rostros?.length) return null
  return rostros.reduce((mayor, rostro) =>
    rostro.rectangulo.ancho * rostro.rectangulo.alto > mayor.rectangulo.ancho * mayor.rectangulo.alto ? rostro : mayor,
  )
}

/**
 * Rectángulo de la imagen (píxeles del frame) → caja en el elemento <video> mostrado.
 * El video llena su caja con `object-fit: cover` (misma escala en ambos ejes, centrado y recortado) y se ve
 * espejado: primero se espeja en la imagen, x' = anchoImg − (x + ancho), y luego se escala y se desplaza.
 *
 * @param {{x:number,y:number,ancho:number,alto:number}} rect
 * @param {{ancho:number,alto:number}} imagen   tamaño del frame analizado
 * @param {{ancho:number,alto:number}} mostrado tamaño de la caja del video en pantalla
 */
export function recuadroEnPantalla(rect, imagen, mostrado, { espejado = true } = {}) {
  const escala = Math.max(mostrado.ancho / imagen.ancho, mostrado.alto / imagen.alto)
  const desplazamientoX = (mostrado.ancho - imagen.ancho * escala) / 2
  const desplazamientoY = (mostrado.alto - imagen.alto * escala) / 2
  const izquierda = espejado ? imagen.ancho - (rect.x + rect.ancho) : rect.x
  return {
    x: izquierda * escala + desplazamientoX,
    y: rect.y * escala + desplazamientoY,
    ancho: rect.ancho * escala,
    alto: rect.alto * escala,
  }
}

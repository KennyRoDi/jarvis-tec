// Estado de la secuencia de arranque que el motor del núcleo lee en cada cuadro. No es estado de React: la
// línea de tiempo lo escribe a 60 fps y nadie se suscribe a él (SPEC §3).

let arranque = null

/** { activo, progreso, beat, barras } mientras corre la secuencia, o null. */
export const leerArranque = () => arranque

export function escribirArranque(valores) {
  arranque = valores
}

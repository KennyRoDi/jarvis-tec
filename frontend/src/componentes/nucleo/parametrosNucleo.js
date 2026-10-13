// Constantes y parámetros por estado del núcleo animado (port de _diseno/jarvis-core.js, SPEC §9).
// Los usan el motor y la telemetría.

export const PARTICULAS = 640
export const ANILLOS = 3
export const BARRAS = 128
export const ORBITAS = 28

/**
 * Parámetros por estado visual. `anillos`: velocidad (rad/s) de los 3 anillos; el resto se interpola hacia el
 * valor del estado actual con k = 3.5 / s.
 */
export const PARAMETROS = Object.freeze({
  reposo: { anillos: [0.1, -0.06, 0.035], giro: 0.12, brillo: 0.5, intensidad: 0.75, respiracion: 1, barrido: 0, orbita: 0, deformacion: 0, hinchazon: 0, gananciaBarras: 0.15 },
  escuchando: { anillos: [0.18, -0.12, 0.06], giro: 0.22, brillo: 1, intensidad: 1.2, respiracion: 0, barrido: 0, orbita: 0, deformacion: 0.35, hinchazon: 0.14, gananciaBarras: 1 },
  pensando: { anillos: [1.5, -2.1, 0.9], giro: 0.8, brillo: 0.7, intensidad: 0.9, respiracion: 0, barrido: 1, orbita: 1, deformacion: 0.08, hinchazon: 0.02, gananciaBarras: 0.3 },
  hablando: { anillos: [0.25, -0.16, 0.08], giro: 0.3, brillo: 0.85, intensidad: 1, respiracion: 0, barrido: 0, orbita: 0, deformacion: 1, hinchazon: 0.08, gananciaBarras: 1 },
})

/** Claves que se interpolan entre estados. */
export const CLAVES_INTERPOLADAS = ['giro', 'brillo', 'intensidad', 'respiracion', 'barrido', 'orbita', 'deformacion', 'hinchazon', 'gananciaBarras']

/** Velocidad de la interpolación exponencial entre estados (1/s). */
export const K_TRANSICION = 3.5

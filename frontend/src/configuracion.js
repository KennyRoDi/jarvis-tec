// Constantes de comportamiento de la interfaz (SPEC §7, tiempos).

/** Cada cuánto se analiza un frame de la cámara (3–5 s según el SPEC; 5 s por las cuotas de Azure y Vision). */
export const INTERVALO_EMOCION_MS = 5000

/** Cada cuánto se reintenta GET /api/salud mientras el backend está desconectado. */
export const REINTENTO_SALUD_MS = 5000

/** Duración de un aviso antes de cerrarse solo. */
export const DURACION_AVISO_MS = 6000

/** Idioma de la transcripción y de la voz de JARVIS. */
export const IDIOMA = 'es-CR'

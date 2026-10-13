// Constantes de comportamiento de la interfaz (SPEC §7, tiempos).

/** Cada cuánto se analiza un frame de la cámara (SPEC §7: 15 s por el plan gratuito de Gemini; más uno al pulsar el micrófono). */
export const INTERVALO_EMOCION_MS = 15000

/** Espera antes del primer análisis, cuando el video ya muestra imagen. */
export const PRIMER_ANALISIS_MS = 2000

/** Cada cuánto se reintenta GET /api/salud mientras el backend está desconectado. */
export const REINTENTO_SALUD_MS = 5000

/** Duración de un aviso antes de cerrarse solo. */
export const DURACION_AVISO_MS = 6000

/** Idioma de la transcripción y de la voz de JARVIS. */
export const IDIOMA = 'es-CR'

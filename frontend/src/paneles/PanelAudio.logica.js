// Lógica del modo «audio» (A-06), separada de la vista para probarla con vitest sin navegador.
// Flujo: audio (grabado o cargado) → POST /api/voz/transcribir → POST /api/asistente/comando (solo interpretar,
// no ejecuta el modelo) → una fila con el texto, la latencia, el proveedor y la intención.

/** Los tipos que acepta /api/voz/transcribir (backend/core/subidas.py, TIPOS_AUDIO) y su límite (§1.3). */
export const TIPOS_ACEPTADOS = Object.freeze(['audio/wav', 'audio/x-wav', 'audio/wave', 'audio/webm', 'audio/ogg'])
export const MAX_BYTES = 5 * 1024 * 1024
export const MAX_HISTORIAL = 5

const tipoBase = (tipo = '') => tipo.split(';')[0].trim().toLowerCase()

/** null si el archivo se puede enviar; si no, el motivo en palabras (se valida antes de subirlo). */
export function validarArchivoAudio(archivo) {
  if (!archivo) return 'No se eligió ningún archivo.'
  if (!TIPOS_ACEPTADOS.includes(tipoBase(archivo.type))) {
    return `Formato no soportado (${archivo.type || 'desconocido'}). Use WAV, WebM u OGG.`
  }
  if (archivo.size === 0) return 'El archivo está vacío.'
  if (archivo.size > MAX_BYTES) return `El archivo pesa ${(archivo.size / 2 ** 20).toFixed(1)} MB; el máximo es 5 MB.`
  return null
}

/**
 * Transcribe `audio` y, si hay texto, lo interpreta como comando. `api` trae `transcribir` e `interpretarComando`
 * (las de api/cliente.js; las pruebas pasan otras). Devuelve la fila del historial.
 */
export async function transcribirEInterpretar(audio, origen, api, reloj = () => performance.now()) {
  const inicio = reloj()
  const resultado = await api.transcribir(audio)
  const idaYVuelta = Math.round(reloj() - inicio)
  const texto = resultado.texto?.trim() ?? ''
  const interpretacion = texto ? await api.interpretarComando(texto) : null
  return {
    origen,
    texto,
    confianza: resultado.confianza ?? 0,
    proveedor: resultado.proveedor ?? '—',
    duracionS: resultado.duracion_s ?? null,
    latenciaServidorMs: resultado.latencia_ms ?? null,
    idaYVueltaMs: idaYVuelta,
    intencion: describirIntencion(interpretacion),
  }
}

/** Qué haría el asistente con el texto: «bitcoin · dias_adelante: 1», «sin comando» o «no se entendió». */
export function describirIntencion(interpretacion) {
  if (!interpretacion) return { reconocido: false, modelo: null, resumen: 'no se entendió el audio' }
  if (!interpretacion.reconocido || !interpretacion.modelo) return { reconocido: false, modelo: null, resumen: 'sin comando' }
  const parametros = Object.entries(interpretacion.parametros ?? {}).map(([clave, valor]) => `${clave}: ${valor}`)
  return {
    reconocido: true,
    modelo: interpretacion.modelo,
    resumen: [interpretacion.modelo, ...parametros].join(' · '),
  }
}

/** La fila nueva primero; se guardan las últimas MAX_HISTORIAL. */
export const agregarAlHistorial = (historial, fila) => [fila, ...historial].slice(0, MAX_HISTORIAL)

/** Resumen de GET /api/voz/info para la cabecera del panel. */
export function describirInfoVoz(info) {
  if (!info) return { proveedor: '—', modelo: 'consultando…' }
  const { modelo } = info
  if (!modelo?.disponible) return { proveedor: info.proveedor, modelo: 'modelo propio no descargado' }
  const cifras = [modelo.cer_val, modelo.wer_val].every((valor) => typeof valor === 'number')
    ? ` · CER ${modelo.cer_val.toFixed(3)} · WER ${modelo.wer_val.toFixed(3)}`
    : ''
  return { proveedor: info.proveedor, modelo: `${modelo.nombre ?? 'propio'}${cifras}` }
}

/** «1.2 s» o «850 ms»; «—» si falta. */
export function formatoMs(milisegundos) {
  if (typeof milisegundos !== 'number') return '—'
  return milisegundos >= 1000 ? `${(milisegundos / 1000).toFixed(2)} s` : `${Math.round(milisegundos)} ms`
}

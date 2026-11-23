// Cliente de la API de JarvisTEC. Cada función corresponde a un endpoint de specs/api_rest_spec.md.
// Con VITE_USAR_MOCKS=true responde con los mocks del contrato (mocks.js) sin llamar al backend.

import { IDIOMA } from '../configuracion'
import { ApiError, errorCancelado, errorSinConexion, errorTiempoAgotado } from './errores'

export { ApiError, CANCELADO, SIN_CONEXION, TIEMPO_AGOTADO } from './errores'

/** Tiempo límite por defecto de una solicitud; el video usa uno mayor (TIEMPO_VIDEO_MS). */
export const TIEMPO_LIMITE_MS = 20000
export const TIEMPO_VIDEO_MS = 180000

/**
 * `fetch` con tiempo límite (que cubre también la lectura del cuerpo) y, opcionalmente, un `signal` de quien llama
 * para cancelarla: entonces rechaza con `CANCELADO`, no con `TIEMPO_AGOTADO` (auditoría A11).
 */
export async function solicitar(ruta, { tiempoLimiteMs = TIEMPO_LIMITE_MS, signal, ...opciones } = {}) {
  const control = new AbortController()
  let agotado = false
  const temporizador = setTimeout(() => {
    agotado = true
    control.abort()
  }, tiempoLimiteMs)
  const alCancelar = () => control.abort()
  if (signal?.aborted) control.abort()
  else signal?.addEventListener('abort', alCancelar, { once: true })
  let respuesta
  let cuerpo
  try {
    respuesta = await fetch(ruta, { ...opciones, signal: control.signal })
    cuerpo = await respuesta.json().catch((error) => {
      if (error?.name === 'AbortError') throw error
      return null
    })
  } catch (error) {
    if (error?.name !== 'AbortError') throw errorSinConexion()
    throw agotado ? errorTiempoAgotado(tiempoLimiteMs) : errorCancelado()
  } finally {
    clearTimeout(temporizador)
    signal?.removeEventListener('abort', alCancelar)
  }
  if (!respuesta.ok) {
    // Un 5xx sin el formato de error de la spec viene del proxy de Vite: FastAPI está caído.
    if (!cuerpo?.error && respuesta.status >= 500) throw errorSinConexion()
    throw new ApiError(respuesta.status, cuerpo?.error ?? { codigo: 'ERROR_INTERNO', mensaje: respuesta.statusText })
  }
  return cuerpo
}

const json = (cuerpo) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(cuerpo),
})

const archivo = (campo, blob, nombre, extras = {}) => {
  const datos = new FormData()
  datos.append(campo, blob, nombre)
  Object.entries(extras)
    .filter(([, valor]) => valor !== undefined && valor !== null)
    .forEach(([clave, valor]) => datos.append(clave, String(valor)))
  return { method: 'POST', body: datos }
}

const nombreAudio = (tipo = '') => (tipo.includes('wav') ? 'audio.wav' : tipo.includes('ogg') ? 'audio.ogg' : 'audio.webm')

const real = {
  // §2 Sistema
  salud: () => solicitar('/api/salud'),
  listarModelos: () => solicitar('/api/modelos'),
  metricasLatencia: () => solicitar('/api/metricas/latencia'),

  // §3 Modelos de ML
  infoModelo: (slug) => solicitar(`/api/modelos/${slug}/info`),
  predecir: (slug, entrada) => solicitar(`/api/modelos/${slug}/predecir`, json(entrada)),

  // §4 Asistente de voz
  // El nombre lleva la extensión del tipo real del blob (WAV de la grabadora o webm/ogg del respaldo).
  transcribir: (audioBlob, idioma = IDIOMA) =>
    solicitar('/api/voz/transcribir', archivo('audio', audioBlob, nombreAudio(audioBlob.type), { idioma })),
  infoVoz: () => solicitar('/api/voz/info'),
  interpretarComando: (texto, emocion = null) => solicitar('/api/asistente/comando', json({ texto, emocion })),

  // §5 Visión facial
  detectarEmocion: (imagenBlob) => solicitar('/api/vision/emocion', archivo('imagen', imagenBlob, 'frame.jpg')),
  /** @param {{ modelo?: string, recortarRostro?: boolean, signal?: AbortSignal }} opciones */
  clasificarImagen: (imagenBlob, { modelo, recortarRostro, signal } = {}) => solicitar('/api/vision/clasificar', {
    ...archivo('imagen', imagenBlob, 'imagen.jpg', { modelo, recortar_rostro: recortarRostro }),
    signal,
  }),
  /** @param {{ modelo?: string, cadaN?: number, signal?: AbortSignal }} opciones */
  clasificarVideo: (videoBlob, { modelo, cadaN, signal } = {}) => solicitar('/api/vision/video', {
    ...archivo('video', videoBlob, videoBlob.type?.includes('mp4') ? 'video.mp4' : 'video.webm', { modelo, cada_n: cadaN }),
    tiempoLimiteMs: TIEMPO_VIDEO_MS,
    signal,
  }),
  listarModelosVision: () => solicitar('/api/vision/modelos'),
}

// Los mocks se importan bajo demanda: sin VITE_USAR_MOCKS la rama desaparece del build y sus datos
// (mocks/modelos.json) no llegan a la app de escritorio.
const desdeMocks = (nombre) => async (...args) => (await import('./mocks')).mocks[nombre](...args)
const fuente =
  import.meta.env.VITE_USAR_MOCKS === 'true'
    ? Object.fromEntries(Object.keys(real).map((nombre) => [nombre, desdeMocks(nombre)]))
    : real

// Latencia de la última llamada (telemetría «LAT» del núcleo).
let alMedirLatencia = () => {}
export const observarLatencia = (alMedir) => {
  alMedirLatencia = alMedir
}
const medida = (peticion) => async (...args) => {
  const inicio = performance.now()
  try {
    return await peticion(...args)
  } finally {
    alMedirLatencia(Math.round(performance.now() - inicio))
  }
}
const api = Object.fromEntries(Object.entries(fuente).map(([nombre, peticion]) => [nombre, medida(peticion)]))

export const {
  salud, listarModelos, metricasLatencia, infoModelo, predecir, transcribir, infoVoz, interpretarComando,
  detectarEmocion, clasificarImagen, clasificarVideo, listarModelosVision,
} = api

/** Nombres de las funciones de la API: los mocks deben implementar exactamente estos (mocks.test.js). */
export const ENDPOINTS = Object.freeze(Object.keys(real))

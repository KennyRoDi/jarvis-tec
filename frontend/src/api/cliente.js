// Cliente de la API de JarvisTEC. Cada función corresponde a un endpoint de specs/api_rest_spec.md.
// Con VITE_USAR_MOCKS=true responde con los mocks del contrato (mocks.js) sin llamar al backend.

import { ApiError, errorSinConexion } from './errores'

export { ApiError, SIN_CONEXION } from './errores'

async function solicitar(ruta, opciones = {}) {
  let respuesta
  try {
    respuesta = await fetch(ruta, opciones)
  } catch {
    throw errorSinConexion()
  }
  const cuerpo = await respuesta.json().catch(() => null)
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
  Object.entries(extras).forEach(([clave, valor]) => datos.append(clave, valor))
  return { method: 'POST', body: datos }
}

const nombreAudio = (tipo = '') => (tipo.includes('wav') ? 'audio.wav' : tipo.includes('ogg') ? 'audio.ogg' : 'audio.webm')

const real = {
  // §2 Sistema
  salud: () => solicitar('/api/salud'),
  listarModelos: () => solicitar('/api/modelos'),

  // §3 Modelos de ML
  infoModelo: (slug) => solicitar(`/api/modelos/${slug}/info`),
  predecir: (slug, entrada) => solicitar(`/api/modelos/${slug}/predecir`, json(entrada)),

  // §4 Asistente de voz
  // El nombre lleva la extensión del tipo real del blob (WAV de la grabadora o webm/ogg del respaldo).
  transcribir: (audioBlob, idioma = 'es-CR') =>
    solicitar('/api/voz/transcribir', archivo('audio', audioBlob, nombreAudio(audioBlob.type), { idioma })),
  interpretarComando: (texto, emocion = null) => solicitar('/api/asistente/comando', json({ texto, emocion })),

  // §5 Visión facial
  detectarEmocion: (imagenBlob) => solicitar('/api/vision/emocion', archivo('imagen', imagenBlob, 'frame.jpg')),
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
  salud, listarModelos, infoModelo, predecir, transcribir, interpretarComando, detectarEmocion,
} = api

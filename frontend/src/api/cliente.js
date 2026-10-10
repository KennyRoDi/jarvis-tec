// Cliente de la API de JarvisTEC. Cada función corresponde a un endpoint de specs/api_rest_spec.md.
// Con VITE_USAR_MOCKS=true responde con los mocks del contrato (mocks.js) sin llamar al backend.

import { mocks } from './mocks'

export class ApiError extends Error {
  constructor(status, { codigo, mensaje, detalle }) {
    super(mensaje)
    this.status = status
    this.codigo = codigo
    this.detalle = detalle
  }
}

// Código propio del frontend (no está en la spec): el backend no responde. Ver frontend/SPEC.md §6.
export const SIN_CONEXION = 'SIN_CONEXION'
const sinConexion = () =>
  new ApiError(0, { codigo: SIN_CONEXION, mensaje: 'Sin conexión con el backend.', detalle: null })

async function solicitar(ruta, opciones = {}) {
  let respuesta
  try {
    respuesta = await fetch(ruta, opciones)
  } catch {
    throw sinConexion()
  }
  const cuerpo = await respuesta.json().catch(() => null)
  if (!respuesta.ok) {
    // Un 5xx sin el formato de error de la spec viene del proxy de Vite: FastAPI está caído.
    if (!cuerpo?.error && respuesta.status >= 500) throw sinConexion()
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

const real = {
  // §2 Sistema
  salud: () => solicitar('/api/salud'),
  listarModelos: () => solicitar('/api/modelos'),

  // §3 Modelos de ML
  infoModelo: (slug) => solicitar(`/api/modelos/${slug}/info`),
  predecir: (slug, entrada) => solicitar(`/api/modelos/${slug}/predecir`, json(entrada)),

  // §4 Asistente de voz
  transcribir: (audioBlob, idioma = 'es-CR') =>
    solicitar('/api/voz/transcribir', archivo('audio', audioBlob, 'audio.webm', { idioma })),
  interpretarComando: (texto, emocion = null) => solicitar('/api/asistente/comando', json({ texto, emocion })),

  // §5 Visión facial
  detectarEmocion: (imagenBlob) => solicitar('/api/vision/emocion', archivo('imagen', imagenBlob, 'frame.jpg')),
}

const fuente = import.meta.env.VITE_USAR_MOCKS === 'true' ? mocks : real

// Latencia de la última llamada (telemetría «LAT» del núcleo).
let alMedirLatencia = () => {}
export const observarLatencia = (fn) => {
  alMedirLatencia = fn
}
const medida = (fn) => async (...args) => {
  const inicio = performance.now()
  try {
    return await fn(...args)
  } finally {
    alMedirLatencia(Math.round(performance.now() - inicio))
  }
}
const api = Object.fromEntries(Object.entries(fuente).map(([nombre, fn]) => [nombre, medida(fn)]))

export const {
  salud, listarModelos, infoModelo, predecir, transcribir, interpretarComando, detectarEmocion,
} = api

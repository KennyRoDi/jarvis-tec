// Mocks del contrato (specs/api_rest_spec.md). Se activan con VITE_USAR_MOCKS=true para trabajar la interfaz
// sin el backend.
// - Modelos: respuestas reales de los 10 routers de Dev A (mocks/modelos.json), con los ejemplos de la spec
//   por encima (ESPEC_*). Si cambia la spec, se actualizan aquí.
// - /predecir valida como el backend (required, rangos, enum y tipos estrictos) y responde 422 o 503.

import { ApiError, errorSinConexion } from './errores'
import datos from './mocks/modelos.json'
import { leerParametrosDesarrollo } from '../utilidades/desarrollo'
import { camposDesdeEsquema, validarEntrada } from '../utilidades/esquema'

// ?err=api|noface|unknown (SPEC §10) simula ese error; camdenied lo simula useCamara.
const ERROR_SIMULADO = typeof window === 'undefined' ? null : leerParametrosDesarrollo(window.location.search).error
const sinTildes = (texto) => texto.normalize('NFD').replace(/[\u0300-\u036f]/g, '').toLowerCase()

const esperar = (milisegundos = 400) => new Promise((resolver) => setTimeout(resolver, milisegundos))
const copia = (valor) => structuredClone(valor)

// Ejemplos de la spec (§2 y §3): prevalecen sobre los datos reales.
const ESPEC_MODELOS = {
  bitcoin: { comandos: ['precio del bitcoin', 'bitcoin mañana'], entrenado: false },
  autos: { comandos: ['precio de un auto', 'cuánto vale mi carro'], entrenado: true },
}
const ESPEC_INFO = {
  autos: { metricas: { r2: 0.95, mae: 0.61, rmse: 0.98 }, entrada_ejemplo: { year: 2014, present_price: 5.59 } },
}
const ESPEC_PREDICCION = {
  autos: {
    modelo: 'autos', prediccion: 3.42, unidad: 'lakhs INR', probabilidades: null,
    texto: 'El precio estimado del vehículo es 3.42 lakhs INR.',
  },
}

const MODELOS = datos.modelos.map((modelo) => ({ ...modelo, ...ESPEC_MODELOS[modelo.slug] }))

function info(slug) {
  const modelo = MODELOS.find((candidato) => candidato.slug === slug)
  if (!modelo) throw new ApiError(404, { codigo: 'NO_ENCONTRADO', mensaje: `No existe el modelo '${slug}'.` })
  const real = datos.info[slug]
  const espec = ESPEC_INFO[slug] ?? {}
  return {
    ...real,
    ...modelo,
    metricas: modelo.entrenado ? (espec.metricas ?? real.metricas) : null,
    entrada_ejemplo: { ...real.entrada_ejemplo, ...espec.entrada_ejemplo },
  }
}

// Errores 422 con la forma de FastAPI ({ loc, msg }), que es lo que hoy entrega el backend.
function validar(esquema, entrada) {
  const campos = camposDesdeEsquema(esquema)
  const conocidos = new Set(campos.map((campo) => campo.nombre))
  const detalle = Object.keys(entrada)
    .filter((nombre) => !conocidos.has(nombre))
    .map((nombre) => ({ loc: ['body', nombre], msg: 'Extra inputs are not permitted' }))
  for (const campo of campos) {
    const valor = entrada[campo.nombre]
    if ((campo.tipo === 'entero' || campo.tipo === 'numero') && valor != null && typeof valor !== 'number') {
      detalle.push({ loc: ['body', campo.nombre], msg: 'Input should be a valid number' })
    }
  }
  for (const [nombre, mensaje] of Object.entries(validarEntrada(campos, entrada))) {
    detalle.push({ loc: ['body', nombre], msg: mensaje })
  }
  if (detalle.length) {
    throw new ApiError(422, { codigo: 'VALIDACION', mensaje: 'La entrada no cumple el esquema del modelo.', detalle })
  }
}

const respuestas = {
  salud: async () => ({ estado: 'ok', version: '0.1.0' }),

  listarModelos: async () => {
    await esperar(300)
    return { modelos: copia(MODELOS) }
  },

  infoModelo: async (slug) => {
    await esperar(200)
    return copia(info(slug))
  },

  predecir: async (slug, entrada = {}) => {
    await esperar()
    const datosModelo = info(slug)
    if (!datosModelo.entrenado) {
      throw new ApiError(503, { codigo: 'MODELO_NO_ENTRENADO', mensaje: `El modelo '${slug}' aún no ha sido entrenado.` })
    }
    validar(datosModelo.esquema_entrada, entrada)
    return copia(ESPEC_PREDICCION[slug] ?? datos.prediccion[slug])
  },

  metricasLatencia: async () => {
    await esperar(150)
    return copia(ESPEC_LATENCIA)
  },

  transcribir: async () => {
    await esperar(800)
    return {
      texto: 'jarvis precio del bitcoin para mañana', confianza: 0.93, idioma: 'es-CR',
      proveedor: 'mock', duracion_s: 2.4, latencia_ms: 812.5,
    }
  },

  infoVoz: async () => {
    await esperar(150)
    return {
      proveedor: 'mock', proveedores: ['azure', 'propio', 'mock'],
      modelo: { nombre: 'xlsr_ctc', disponible: true, wer_val: 0.31, cer_val: 0.12 }, max_duracion_s: 15,
    }
  },

  interpretarComando: async (texto, emocion = null) => {
    await esperar(300)
    const limpio = sinTildes(texto)
    const modelo = ERROR_SIMULADO === 'unknown' ? null : MODELOS.find((candidato) => candidato.comandos.some((comando) => limpio.includes(sinTildes(comando))))
    if (!modelo) {
      return {
        reconocido: false, modelo: null, parametros: {}, emocion,
        respuesta_texto: 'No entendí el comando. Puede pedirme, por ejemplo, el precio del bitcoin.',
      }
    }
    const parametros = /\bmanana\b/.test(limpio) && modelo.slug === 'bitcoin' ? { dias_adelante: 1 } : {}
    return { reconocido: true, modelo: modelo.slug, parametros, emocion, respuesta_texto: `Consultando el modelo: ${modelo.nombre}.` }
  },

  detectarEmocion: async () => {
    await esperar()
    if (ERROR_SIMULADO === 'noface') return { cantidad: 0, proveedor: 'mock', latencia_ms: 0, rostros: [] }
    return {
      cantidad: 1,
      proveedor: 'mock',
      latencia_ms: 640.3,
      rostros: [{
        rectangulo: { ...RECTANGULO },
        emocion_dominante: 'felicidad',
        clasificado: true,
        puntajes: {
          felicidad: 0.91, tristeza: 0.01, enojo: 0.0, sorpresa: 0.05,
          miedo: 0.0, desprecio: 0.0, disgusto: 0.0, neutral: 0.03,
        },
      }],
    }
  },

  // Etapa 2 (spec §5): clasificación con los modelos propios
  clasificarImagen: async (_imagen, { modelo, recortarRostro = true } = {}) => {
    await esperar(200)
    const elegido = modeloVision(modelo)
    if (ERROR_SIMULADO === 'noface' && recortarRostro) {
      return { modelo: elegido.nombre, proveedor: 'mock', rostro: null, clase: null, confianza: null, puntajes: {}, latencia_ms: 30.0 }
    }
    return {
      modelo: elegido.nombre, proveedor: 'mock', rostro: recortarRostro ? { ...RECTANGULO } : null,
      clase: 'felicidad', confianza: 0.91, puntajes: { felicidad: 0.91, tristeza: 0.02, sorpresa: 0.04, neutral: 0.03 },
      latencia_ms: 31.2,
    }
  },

  clasificarVideo: async (_video, { modelo, cadaN = 1 } = {}) => {
    await esperar(1200)
    if (!Number.isInteger(cadaN) || cadaN < 1) {
      throw new ApiError(422, { codigo: 'VALIDACION', mensaje: 'La solicitud no cumple el esquema.', detalle: [{ loc: ['body', 'cada_n'] }] })
    }
    return videoSimulado(modeloVision(modelo).nombre, cadaN)
  },

  listarModelosVision: async () => {
    await esperar(150)
    return copia(ESPEC_MODELOS_VISION)
  },
}

// ---- Etapa 2: datos de ejemplo de la spec (§2 y §5)
const RECTANGULO = { x: 120, y: 80, ancho: 160, alto: 160 }
const CLASES_VISION = ['felicidad', 'tristeza', 'sorpresa', 'neutral']
const ESPEC_MODELOS_VISION = {
  proveedor: 'mock',
  predeterminado: 'efficientnet_b0',
  modelos: [
    { nombre: 'mobilenet_v3', arquitectura: 'MobileNetV3-Large', disponible: true, clases: CLASES_VISION,
      metricas: { accuracy: 0.86, f1_macro: 0.85, f1_macro_validacion: 0.84, ms_por_imagen: 18.4 }, advertencia: null, motivo: null },
    { nombre: 'efficientnet_b0', arquitectura: 'EfficientNet-B0', disponible: true, clases: CLASES_VISION,
      metricas: { accuracy: 0.88, f1_macro: 0.87, f1_macro_validacion: 0.86, ms_por_imagen: 41.0 }, advertencia: null, motivo: null },
  ],
}
const ESPEC_LATENCIA = {
  operaciones: [
    { operacion: 'vision.clasificar', proveedor: 'propio', n: 120, media_ms: 34.1, mediana_ms: 31.2, p95_ms: 48.0, ultima_ms: 30.9 },
    { operacion: 'voz.transcribir', proveedor: 'propio', n: 15, media_ms: 910.4, mediana_ms: 870.0, p95_ms: 1320.5, ultima_ms: 840.2 },
  ],
}

function modeloVision(nombre) {
  const elegido = ESPEC_MODELOS_VISION.modelos.find((modelo) => modelo.nombre === (nombre ?? ESPEC_MODELOS_VISION.predeterminado))
  if (!elegido) throw new ApiError(404, { codigo: 'NO_ENCONTRADO', mensaje: `No existe el modelo de visión '${nombre}'.` })
  return elegido
}

/** 3 s a 30 FPS: neutral, luego felicidad, y el último cuadro de cada segundo sin rostro (igual que el mock del backend). */
function videoSimulado(modelo, cadaN) {
  const fps = 30
  const cuadros = []
  const resumen = {}
  for (let indice = 0; indice < 90; indice += cadaN) {
    const posicion = indice % 30
    const sinRostro = posicion === 29
    const clase = sinRostro ? null : posicion < 20 ? 'neutral' : 'felicidad'
    cuadros.push({
      indice, t_seg: Math.round((indice / fps) * 1000) / 1000, rostro: sinRostro ? null : { ...RECTANGULO },
      clase, confianza: sinRostro ? null : 0.82,
    })
    resumen[clase ?? 'sin_rostro'] = (resumen[clase ?? 'sin_rostro'] ?? 0) + 1
  }
  return {
    modelo, proveedor: 'mock', fps_origen: fps, frames_total: 90, frames_procesados: cuadros.length,
    fps_inferencia: 27.4, latencia_ms_media: 36.5, cuadros, resumen,
  }
}

// ?err=api: el backend «no responde» en todas las llamadas.
export const mocks = Object.fromEntries(
  Object.entries(respuestas).map(([nombre, responder]) => [
    nombre,
    ERROR_SIMULADO === 'api'
      ? async () => {
          await esperar()
          throw errorSinConexion()
        }
      : responder,
  ]),
)

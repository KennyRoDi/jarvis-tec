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

  transcribir: async () => {
    await esperar(800)
    return { texto: 'jarvis precio del bitcoin para mañana', confianza: 0.93, idioma: 'es-CR' }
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
    if (ERROR_SIMULADO === 'noface') return { cantidad: 0, rostros: [] }
    return {
      cantidad: 1,
      rostros: [{
        rectangulo: { x: 120, y: 80, ancho: 160, alto: 160 },
        emocion_dominante: 'felicidad',
        puntajes: {
          felicidad: 0.91, tristeza: 0.01, enojo: 0.0, sorpresa: 0.05,
          miedo: 0.0, desprecio: 0.0, disgusto: 0.0, neutral: 0.03,
        },
      }],
    }
  },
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

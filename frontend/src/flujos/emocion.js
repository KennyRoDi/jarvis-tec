// Análisis de emoción (SPEC §8, flujo 1, y §6). `useEmocion` registra cómo capturar un frame y programa el
// análisis periódico; el flujo de voz pide uno extra al pulsar el micrófono con `analizarEmocion()`.

import { detectarEmocion, SIN_CONEXION } from '../api/cliente'
import { useStore } from '../estado/store'
import { rostroPrincipal } from '../utilidades/camara'

export const ESTADOS_ANALISIS = Object.freeze({
  INACTIVO: 'inactivo',
  ACTIVO: 'activo',
  DESARROLLO: 'desarrollo',
  CUOTA: 'cuota',
})

let capturar = null
let enCurso = null
let avisoVisionMostrado = false

/** Registra la función que devuelve el frame actual como Blob JPEG (o null). Devuelve la función para quitarla. */
export function registrarCaptura(funcionCaptura) {
  capturar = funcionCaptura
  return () => {
    if (capturar === funcionCaptura) capturar = null
  }
}

/** La emoción que se envía al comando: la dominante del último análisis, o null si no hubo rostro. */
export const emocionActual = () => useStore.getState().emocion?.dominante ?? null

/** El análisis se pausó hasta recargar (501 o cuota agotada). */
export const analisisPausado = () =>
  [ESTADOS_ANALISIS.DESARROLLO, ESTADOS_ANALISIS.CUOTA].includes(useStore.getState().analisis.estado)

/** Guarda el resultado de /api/vision/emocion con su rostro principal (el de mayor área). */
export function guardarResultado(resultado) {
  const principal = rostroPrincipal(resultado.rostros)
  useStore.getState().setEmocion({
    cantidad: resultado.cantidad,
    rostros: resultado.rostros,
    principal,
    dominante: principal?.emocion_dominante ?? null,
  })
}

/** Traduce un error del análisis al estado del §6. */
export function manejarErrorEmocion(error) {
  const estado = useStore.getState()
  if (error?.codigo === SIN_CONEXION) {
    estado.marcarDesconectada()
  } else if (error?.status === 501) {
    estado.setAnalisis({ estado: ESTADOS_ANALISIS.DESARROLLO, proximo: null })
  } else if (error?.status === 502 && error.detalle?.motivo === 'cuota') {
    estado.setAnalisis({ estado: ESTADOS_ANALISIS.CUOTA, proximo: null })
    estado.mostrarAviso('Se alcanzó el límite gratuito diario del análisis de emociones.')
  } else if (error?.status === 502) {
    if (!avisoVisionMostrado) estado.mostrarAviso('Falló el servicio de visión.')
    avisoVisionMostrado = true
  } else {
    estado.mostrarAviso(error?.mensaje || 'No se pudo analizar la emoción.')
  }
}

/**
 * Analiza el frame actual y devuelve la emoción dominante (o la última conocida si no se pudo). Si ya hay un
 * análisis en curso, espera ese mismo. No hace nada si el análisis está pausado o no hay cámara.
 */
export function analizarEmocion() {
  if (enCurso) return enCurso
  if (analisisPausado() || !capturar) return Promise.resolve(emocionActual())
  enCurso = (async () => {
    try {
      const imagen = await capturar()
      if (!imagen) return emocionActual()
      guardarResultado(await detectarEmocion(imagen))
      avisoVisionMostrado = false
      return emocionActual()
    } catch (error) {
      manejarErrorEmocion(error)
      return emocionActual()
    } finally {
      enCurso = null
    }
  })()
  return enCurso
}

/** Solo para pruebas: olvida el estado del módulo. */
export function reiniciarAnalisis() {
  capturar = null
  enCurso = null
  avisoVisionMostrado = false
}

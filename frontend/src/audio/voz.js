// Voz de JARVIS con window.speechSynthesis (SPEC §4). Mientras habla, la fuente de nivel usa el origen
// «simulada» (un pico por palabra) para animar el núcleo. Sin speechSynthesis o sin voz en español, se simula
// la duración para que el núcleo pase por «hablando» igual.

import { IDIOMA } from '../configuracion'
import { crearOrigenSimulado, soltarOrigen, usarOrigen } from './fuenteNivel'

const PREFERENCIAS = [IDIOMA, 'es-MX', 'es-US', 'es-ES']
const MS_POR_CARACTER = 70
const MINIMO_MS = 2000

let terminarActual = null

const sintesis = () => (typeof window !== 'undefined' && 'speechSynthesis' in window ? window.speechSynthesis : null)

function elegirVoz() {
  const voces = sintesis()?.getVoices() ?? []
  for (const idioma of PREFERENCIAS) {
    const voz = voces.find((v) => v.lang?.replace('_', '-').toLowerCase() === idioma.toLowerCase())
    if (voz) return voz
  }
  return voces.find((v) => v.lang?.toLowerCase().startsWith('es')) ?? null
}

/** Duración estimada de un texto hablado. */
export const duracionEstimada = (texto) => Math.max(MINIMO_MS, texto.length * MS_POR_CARACTER)

/** Lee `texto` en voz alta. La promesa se resuelve al terminar, al fallar o al llamar a `callar()`. */
export function hablar(texto) {
  callar()
  return new Promise((resolver) => {
    let temporizador
    const origen = crearOrigenSimulado()
    usarOrigen(origen)
    const terminar = () => {
      clearTimeout(temporizador)
      soltarOrigen(origen)
      if (terminarActual === terminar) terminarActual = null
      resolver()
    }
    terminarActual = terminar

    const motor = sintesis()
    const voz = motor && elegirVoz()
    // Si las voces aún no cargan, se habla con el idioma y el motor elige; si cargaron y ninguna es
    // española, se simula la duración en silencio.
    const puedeHablar = Boolean(motor && (voz || motor.getVoices().length === 0))
    // Respaldo: algunos motores no emiten onend en textos largos; nunca quedarse en «hablando».
    temporizador = setTimeout(terminar, puedeHablar ? duracionEstimada(texto) * 2 + 3000 : duracionEstimada(texto))
    if (!puedeHablar) return

    const enunciado = new SpeechSynthesisUtterance(texto)
    if (voz) enunciado.voice = voz
    enunciado.lang = voz?.lang ?? IDIOMA
    enunciado.onend = terminar
    enunciado.onerror = terminar
    enunciado.onboundary = (e) => e.name === 'word' && origen.palabra()
    motor.speak(enunciado)
  })
}

/** Corta la voz en curso. */
export function callar() {
  sintesis()?.cancel()
  terminarActual?.()
}

// Las voces cargan de forma asíncrona; pedirlas pronto las deja listas para la primera respuesta.
sintesis()?.getVoices()

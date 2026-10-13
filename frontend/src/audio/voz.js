// Voz de JARVIS con window.speechSynthesis (SPEC §4). Sin speechSynthesis o sin voz en español, se simula la
// duración para que el núcleo pase por «hablando» igual.

import { IDIOMA } from '../configuracion'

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

/**
 * Lee `texto` en voz alta. La promesa se resuelve al terminar, al fallar o al llamar a `callar()`.
 * `alPalabra` se invoca en cada límite de palabra (para animar el núcleo).
 */
export function hablar(texto, { alPalabra } = {}) {
  callar()
  return new Promise((resolver) => {
    let temporizador
    const terminar = () => {
      clearTimeout(temporizador)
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
    if (alPalabra) enunciado.onboundary = (e) => e.name === 'word' && alPalabra()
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

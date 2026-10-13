// Voz de JARVIS con window.speechSynthesis (SPEC §4): voz masculina en español elegida por nombre
// (utilidades/voz.js), tono y velocidad configurables. Mientras habla, la fuente de nivel usa el origen
// «simulada» (un pico por palabra) para animar el núcleo. Sin speechSynthesis o sin voz en español, se simula
// la duración para que el núcleo pase por «hablando» igual.
//
// Variables (frontend/.env.local o el entorno de `npm run dev`):
//   VITE_VOZ            nombre (o parte) de la voz a usar; manda sobre la elección automática
//   VITE_VOZ_TONO       pitch 0–2 (por defecto 0.85)
//   VITE_VOZ_VELOCIDAD  rate 0.5–2 (por defecto 1.0)

import { IDIOMA } from '../configuracion'
import { elegirVoz, numeroEntorno } from '../utilidades/voz'
import { crearOrigenSimulado, soltarOrigen, usarOrigen } from './fuenteNivel'

const PREFERIDA = import.meta.env.VITE_VOZ
const TONO = numeroEntorno(import.meta.env.VITE_VOZ_TONO, 0.85, 0, 2)
const VELOCIDAD = numeroEntorno(import.meta.env.VITE_VOZ_VELOCIDAD, 1, 0.5, 2)
const MS_POR_CARACTER = 70
const MINIMO_MS = 2000

let terminarActual = null

const sintesis = () => (typeof window !== 'undefined' && 'speechSynthesis' in window ? window.speechSynthesis : null)

const vozElegida = () => elegirVoz(sintesis()?.getVoices() ?? [], { preferida: PREFERIDA }).voz

/** Duración estimada de un texto hablado. */
export const duracionEstimada = (texto) => Math.max(MINIMO_MS, (texto.length * MS_POR_CARACTER) / VELOCIDAD)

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
    const voz = motor && vozElegida()
    // Si las voces aún no cargan, se habla con el idioma y el motor elige; si cargaron y ninguna es
    // española, se simula la duración en silencio.
    const puedeHablar = Boolean(motor && (voz || motor.getVoices().length === 0))
    // Respaldo: algunos motores no emiten onend en textos largos; nunca quedarse en «hablando».
    temporizador = setTimeout(terminar, puedeHablar ? duracionEstimada(texto) * 2 + 3000 : duracionEstimada(texto))
    if (!puedeHablar) return

    const enunciado = new SpeechSynthesisUtterance(texto)
    if (voz) enunciado.voice = voz
    enunciado.lang = voz?.lang ?? IDIOMA
    enunciado.pitch = TONO
    enunciado.rate = VELOCIDAD
    enunciado.onend = terminar
    enunciado.onerror = terminar
    enunciado.onboundary = (evento) => evento.name === 'word' && origen.palabra()
    motor.speak(enunciado)
  })
}

/** Corta la voz en curso. */
export function callar() {
  sintesis()?.cancel()
  terminarActual?.()
}

/** Solo desarrollo: tabla de voces disponibles y la elegida, para fijar VITE_VOZ. */
function mostrarVoces() {
  const voces = sintesis()?.getVoices() ?? []
  if (!voces.length) return
  const { voz, motivo } = elegirVoz(voces, { preferida: PREFERIDA })
  console.log(`[voz] elegida: ${voz ? `${voz.name} (${voz.lang})` : 'ninguna'} · motivo: ${motivo} · tono ${TONO} · velocidad ${VELOCIDAD}`)
  console.table(voces.map((vozDisponible) => ({ nombre: vozDisponible.name, idioma: vozDisponible.lang, local: vozDisponible.localService, elegida: vozDisponible === voz ? '◀' : '' })))
}

// Las voces cargan de forma asíncrona; pedirlas pronto las deja listas para la primera respuesta.
const motorInicial = sintesis()
if (motorInicial) {
  motorInicial.getVoices()
  if (import.meta.env.DEV) {
    motorInicial.addEventListener?.('voiceschanged', mostrarVoces)
    mostrarVoces()
  }
}

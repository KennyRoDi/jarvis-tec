// Fuente de nivel única (SPEC §4): un valor 0–1 por cuadro que el motor del núcleo lee en su
// requestAnimationFrame. El origen activo se cambia con usarOrigen(); los tres son intercambiables:
//   microfono  AnalyserNode sobre el stream del micrófono (RMS), sin conectarlo a la salida
//   elemento   MediaElementSource → AnalyserNode → salida; en modo «beat», energía de graves para la intro
//   simulada   envolvente por palabra para speechSynthesis (pulsos con onboundary o automáticos)

import { obtenerContexto } from './contexto'

export const ORIGENES = Object.freeze({ MICROFONO: 'microfono', ELEMENTO: 'elemento', SIMULADA: 'simulada' })

const limitar = (valor) => Math.max(0, Math.min(1, valor))

let origen = null

/** Activa `nuevo` (o ninguno con null) y libera el anterior. */
export function usarOrigen(nuevo) {
  if (origen === nuevo) return
  origen?.liberar?.()
  origen = nuevo ?? null
}

/** Suelta `anterior` solo si sigue activo (otro flujo pudo haberlo reemplazado). */
export function soltarOrigen(anterior) {
  if (origen === anterior) usarOrigen(null)
}

/** Nivel actual 0–1, o null si no hay origen activo (el motor usa entonces su propia simulación). */
export function leerNivel() {
  return origen ? limitar(origen.leer(performance.now())) : null
}

export const tipoOrigen = () => origen?.tipo ?? null

/**
 * Envolvente de voz sintetizada. `palabra()` dispara un pico (llamarlo en cada onboundary). Si pasan 700 ms
 * sin eventos (algunas voces de WebView2 no los emiten), genera palabras al azar con la misma envolvente.
 */
export function crearOrigenSimulado() {
  let ultimo = performance.now()
  let ultimaSenal = -Infinity
  let palabra = null
  let pausaHasta = 0
  let objetivo = 0
  let nivel = 0

  const iniciarPalabra = (ahora) => {
    palabra = { inicio: ahora, duracion: 160 + Math.random() * 300, pico: 0.5 + Math.random() * 0.5 }
  }

  return {
    tipo: ORIGENES.SIMULADA,
    palabra() {
      const ahora = performance.now()
      ultimaSenal = ahora
      iniciarPalabra(ahora)
    },
    leer(ahora) {
      const deltaSegundos = Math.min(0.05, (ahora - ultimo) / 1000)
      ultimo = ahora
      if (palabra) {
        const fase = (ahora - palabra.inicio) / palabra.duracion
        if (fase >= 1) {
          palabra = null
          pausaHasta = ahora + 50 + Math.random() * 140
          objetivo = 0.06
        } else {
          objetivo = Math.sin(Math.PI * fase) * palabra.pico * (0.85 + 0.15 * Math.sin(ahora * 0.06))
        }
      } else if (ahora >= pausaHasta && ahora - ultimaSenal > 700) {
        iniciarPalabra(ahora)
      } else {
        objetivo = 0.06
      }
      nivel += (objetivo - nivel) * Math.min(1, deltaSegundos * 18)
      return nivel + (Math.random() - 0.5) * 0.04
    },
  }
}

function crearAnalizador(contexto) {
  const analizador = contexto.createAnalyser()
  analizador.fftSize = 256
  return analizador
}

/** RMS de la forma de onda (0–1) de un AnalyserNode, amplificado para voz hablada. */
function nivelEficaz(analizador, muestras) {
  analizador.getByteTimeDomainData(muestras)
  let suma = 0
  for (const muestra of muestras) {
    const amplitud = (muestra - 128) / 128
    suma += amplitud * amplitud
  }
  return limitar(Math.sqrt(suma / muestras.length) * 4)
}

/**
 * Origen desde un <audio>. modo 'beat' (intro): golpes de graves frente a su media móvil; modo 'rms': volumen.
 * `sonando()` indica si ya se detectó audio real (para que la intro use el beat simulado si no hay).
 * Un elemento solo puede conectarse una vez a un AudioContext: crear un <audio> nuevo por reproducción.
 */
export function crearOrigenElemento(elemento, { modo = 'beat' } = {}) {
  const contexto = obtenerContexto()
  if (!contexto) return null
  const fuente = contexto.createMediaElementSource(elemento)
  const analizador = crearAnalizador(contexto)
  fuente.connect(analizador)
  analizador.connect(contexto.destination)
  const frecuencias = new Uint8Array(analizador.frequencyBinCount)
  const muestras = new Uint8Array(analizador.fftSize)
  let media = 0
  let golpe = 0
  let hayAudio = false

  return {
    tipo: ORIGENES.ELEMENTO,
    sonando: () => hayAudio,
    leer() {
      if (modo === 'rms') return nivelEficaz(analizador, muestras)
      analizador.getByteFrequencyData(frecuencias)
      let suma = 0
      for (let banda = 1; banda < 7; banda++) suma += frecuencias[banda]
      const nivel = suma / 6 / 255
      if (nivel > 0.02) hayAudio = true
      media = media * 0.95 + nivel * 0.05
      golpe = Math.max(Math.max(0, (nivel - media) * 5), golpe * 0.88)
      return limitar(golpe + nivel * nivel * 0.4)
    },
    liberar() {
      fuente.disconnect()
      analizador.disconnect()
    },
  }
}

/** Origen desde el stream del micrófono (se usa en la fase de cámara y voz). No suena por los altavoces. */
export function crearOrigenMicrofono(stream) {
  const contexto = obtenerContexto()
  if (!contexto) return null
  const fuente = contexto.createMediaStreamSource(stream)
  const analizador = crearAnalizador(contexto)
  fuente.connect(analizador)
  const muestras = new Uint8Array(analizador.fftSize)
  return {
    tipo: ORIGENES.MICROFONO,
    leer: () => nivelEficaz(analizador, muestras),
    liberar() {
      fuente.disconnect()
      analizador.disconnect()
    },
  }
}

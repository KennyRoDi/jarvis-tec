// Audio de la intro (SPEC §3 y §4): el MP3 pasa por un AnalyserNode (origen «elemento» en modo beat) y la
// línea de tiempo lee el beat de los graves. Si el archivo no existe o no suena, leerBeat() devuelve null y la
// secuencia usa el beat simulado, en silencio y sin errores visibles.
//
// El archivo vive en frontend/public/audio/intro.mp3 (versionado; pista sintética propia, CC0: ver herramientas/generar_intro.py).

import { crearOrigenElemento } from './fuenteNivel'

const RUTA = `${import.meta.env.BASE_URL}audio/intro.mp3`

export function reproducirIntro() {
  // Un <audio> nuevo por reproducción: un elemento solo se puede conectar una vez a un AudioContext.
  const audio = new Audio(RUTA)
  audio.preload = 'auto'
  let origen = null
  try {
    origen = crearOrigenElemento(audio, { modo: 'beat' })
  } catch {
    origen = null
  }
  audio.play().catch(() => {})

  return {
    /** Beat 0–1 de los graves, o null mientras no haya audio real. Llamar una vez por cuadro. */
    leerBeat() {
      if (!origen) return null
      const beat = origen.leer()
      return origen.sonando() ? beat : null
    },
    volumen(valor) {
      audio.volume = Math.max(0, Math.min(1, valor))
    },
    detener() {
      audio.pause()
      audio.removeAttribute('src')
      audio.load()
      origen?.liberar()
      origen = null
    },
  }
}

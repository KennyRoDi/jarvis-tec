// Grabadora del micrófono (SPEC §4): WAV PCM 16 kHz mono, el formato que Azure Speech acepta sin convertir.
// AudioWorklet en el AudioContext único → bloques Float32 → al detener, remuestreo y encabezado WAV en JS.
// Respaldos: ScriptProcessorNode si no hay AudioWorklet; MediaRecorder (webm/ogg) si no hay Web Audio.

import { codificarWav, remuestrear, unirBloques } from '../utilidades/wav'
import { activarContexto } from './contexto'

export const MINIMO_MS = 400
export const LIMITE_MS = 15000

// Procesador del worklet en un Blob: copia el canal 0 de cada bloque de 128 muestras al hilo principal.
const CODIGO_PROCESADOR = `
class CapturaJarvis extends AudioWorkletProcessor {
  process(entradas) {
    const canal = entradas[0] && entradas[0][0]
    if (canal) this.port.postMessage(canal.slice(0))
    return true
  }
}
registerProcessor('captura-jarvis', CapturaJarvis)
`
const modulosCargados = new WeakMap()

function cargarProcesador(contexto) {
  if (!modulosCargados.has(contexto)) {
    const url = URL.createObjectURL(new Blob([CODIGO_PROCESADOR], { type: 'application/javascript' }))
    modulosCargados.set(contexto, contexto.audioWorklet.addModule(url).finally(() => URL.revokeObjectURL(url)))
  }
  return modulosCargados.get(contexto)
}

async function crearNodoCaptura(contexto, alBloque) {
  if (contexto.audioWorklet && typeof AudioWorkletNode !== 'undefined') {
    try {
      await cargarProcesador(contexto)
      const nodo = new AudioWorkletNode(contexto, 'captura-jarvis', { channelCount: 1, channelCountMode: 'explicit' })
      nodo.port.onmessage = (evento) => alBloque(evento.data)
      return { nodo, soltar: () => (nodo.port.onmessage = null) }
    } catch {
      // sigue con ScriptProcessor
    }
  }
  const nodo = contexto.createScriptProcessor(4096, 1, 1)
  nodo.onaudioprocess = (evento) => alBloque(evento.inputBuffer.getChannelData(0).slice(0))
  return { nodo, soltar: () => (nodo.onaudioprocess = null) }
}

async function grabarConWebAudio(contexto, stream) {
  const bloques = []
  const fuente = contexto.createMediaStreamSource(stream)
  // Los nodos de captura deben llegar al destino para procesarse, pero con ganancia 0: nada suena.
  const silencio = contexto.createGain()
  silencio.gain.value = 0
  silencio.connect(contexto.destination)
  const captura = await crearNodoCaptura(contexto, (bloque) => bloques.push(bloque))
  fuente.connect(captura.nodo)
  captura.nodo.connect(silencio)

  const soltar = () => {
    captura.soltar()
    fuente.disconnect()
    captura.nodo.disconnect()
    silencio.disconnect()
  }
  return {
    soltar,
    async terminar() {
      soltar()
      const muestras = remuestrear(unirBloques(bloques), contexto.sampleRate)
      return new Blob([codificarWav(muestras)], { type: 'audio/wav' })
    },
  }
}

function grabarConMediaRecorder(stream) {
  const tipo = ['audio/webm;codecs=opus', 'audio/webm', 'audio/ogg;codecs=opus', 'audio/ogg'].find((formato) =>
    window.MediaRecorder?.isTypeSupported?.(formato),
  )
  if (!tipo) throw new Error('El navegador no puede grabar audio.')
  const partes = []
  const grabador = new MediaRecorder(stream, { mimeType: tipo })
  grabador.ondataavailable = (evento) => evento.data.size && partes.push(evento.data)
  grabador.start()
  return {
    soltar: () => grabador.state !== 'inactive' && grabador.stop(),
    terminar: () =>
      new Promise((resolver) => {
        grabador.onstop = () => resolver(new Blob(partes, { type: tipo.split(';')[0] }))
        if (grabador.state === 'inactive') resolver(new Blob(partes, { type: tipo.split(';')[0] }))
        else grabador.stop()
      }),
  }
}

/**
 * Empieza a grabar `stream`. Devuelve { detener(): Promise<Blob|null>, cancelar() }. `detener` da null si la
 * grabación duró menos de MINIMO_MS. A los LIMITE_MS se llama `alLimite` (quien graba decide detener).
 */
export async function iniciarGrabacion(stream, { alLimite } = {}) {
  const inicio = performance.now()
  const contexto = await activarContexto()
  const grabacion = contexto ? await grabarConWebAudio(contexto, stream) : grabarConMediaRecorder(stream)
  const corte = setTimeout(() => alLimite?.(), LIMITE_MS)
  let terminada = false

  return {
    async detener() {
      if (terminada) return null
      terminada = true
      clearTimeout(corte)
      if (performance.now() - inicio < MINIMO_MS) {
        grabacion.soltar()
        return null
      }
      return grabacion.terminar()
    },
    cancelar() {
      if (terminada) return
      terminada = true
      clearTimeout(corte)
      grabacion.soltar()
    },
  }
}

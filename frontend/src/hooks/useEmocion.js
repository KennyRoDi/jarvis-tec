// Análisis periódico de la emoción (SPEC §8, flujo 1): cada INTERVALO_EMOCION_MS dibuja el frame del video en un
// canvas oculto, lo envía como JPEG 0.8 y guarda el resultado (flujos/emocion.js). Se salta si la ventana está
// oculta o hay un análisis en curso, y se detiene tras un 501 o con la cuota de Gemini agotada.

import { useEffect } from 'react'
import { INTERVALO_EMOCION_MS, PRIMER_ANALISIS_MS } from '../configuracion'
import { useStore } from '../estado/store'
import { analisisPausado, analizarEmocion, ESTADOS_ANALISIS, registrarCaptura } from '../flujos/emocion'

const CALIDAD_JPEG = 0.8

/** El frame actual del video como Blob JPEG, o null si aún no hay imagen. */
function capturarFrame(video, lienzo) {
  if (!video?.videoWidth) return Promise.resolve(null)
  lienzo.width = video.videoWidth
  lienzo.height = video.videoHeight
  lienzo.getContext('2d').drawImage(video, 0, 0)
  return new Promise((resolver) => lienzo.toBlob(resolver, 'image/jpeg', CALIDAD_JPEG))
}

export function useEmocion(videoRef) {
  const activa = useStore((estado) => estado.camara.permiso === 'concedido' && estado.camara.ancho != null)

  useEffect(() => {
    if (!activa) return undefined
    const { setAnalisis } = useStore.getState()
    const lienzo = document.createElement('canvas')
    const quitarCaptura = registrarCaptura(() => capturarFrame(videoRef.current, lienzo))
    let temporizador

    const programar = (milisegundos) => {
      if (analisisPausado()) {
        setAnalisis({ proximo: null })
        return
      }
      setAnalisis({ estado: ESTADOS_ANALISIS.ACTIVO, proximo: Date.now() + milisegundos })
      temporizador = setTimeout(ciclo, milisegundos)
    }
    async function ciclo() {
      if (!document.hidden) await analizarEmocion()
      programar(INTERVALO_EMOCION_MS)
    }
    programar(PRIMER_ANALISIS_MS)

    return () => {
      clearTimeout(temporizador)
      quitarCaptura()
      if (!analisisPausado()) setAnalisis({ estado: ESTADOS_ANALISIS.INACTIVO })
      setAnalisis({ proximo: null })
    }
  }, [activa, videoRef])
}

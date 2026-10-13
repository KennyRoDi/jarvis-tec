// Stream de la cámara en el <video> del panel (SPEC §8, flujo 1, y §6). Reutiliza el stream que abrió la
// comprobación del arranque, lo libera al desmontar o si el núcleo vuelve a apagado y permite reintentar tras un
// permiso denegado o una cámara no encontrada. FPS y resolución salen de track.getSettings().

import { useEffect, useState } from 'react'
import { ESTADOS } from '../estado/maquinaNucleo'
import { useStore } from '../estado/store'
import { liberarStream, obtenerStream, PERMISOS, permisoDesdeError } from '../flujos/medios'
import { leerParametrosDesarrollo } from '../utilidades/desarrollo'

const SIN_VIDEO = { ancho: null, alto: null, fps: null }
// Solo desarrollo (SPEC §10): ?err=camdenied simula el permiso denegado sin pedir la cámara.
const CAMARA_DENEGADA_DEV = import.meta.env.DEV && leerParametrosDesarrollo(window.location.search).error === 'camdenied'

export function useCamara(videoRef) {
  const listo = useStore((estado) => estado.nucleo !== ESTADOS.APAGADO && estado.nucleo !== ESTADOS.ARRANCANDO)
  const [intento, setIntento] = useState(0)

  useEffect(() => {
    if (!listo) return undefined
    const { setCamara } = useStore.getState()
    if (CAMARA_DENEGADA_DEV) {
      setCamara({ permiso: PERMISOS.DENEGADO, ...SIN_VIDEO })
      return undefined
    }
    let vigente = true
    const video = videoRef.current

    obtenerStream('video').then(
      (stream) => {
        if (!vigente || !video) return
        video.srcObject = stream
        video.play().catch(() => {})
        const pista = stream.getVideoTracks()[0]
        const ajustes = pista?.getSettings?.() ?? {}
        setCamara({ permiso: PERMISOS.CONCEDIDO, ancho: ajustes.width ?? null, alto: ajustes.height ?? null, fps: ajustes.frameRate ?? null })
        if (pista) pista.onended = () => vigente && setCamara({ permiso: PERMISOS.NO_ENCONTRADO, ...SIN_VIDEO })
      },
      (error) => vigente && setCamara({ permiso: permisoDesdeError(error), ...SIN_VIDEO }),
    )

    return () => {
      vigente = false
      if (video) video.srcObject = null
      liberarStream('video')
      useStore.getState().setCamara(SIN_VIDEO)
    }
  }, [listo, intento, videoRef])

  return { reintentar: () => setIntento((intentoAnterior) => intentoAnterior + 1) }
}

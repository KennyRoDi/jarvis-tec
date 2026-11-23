// Hooks y funciones de PanelImagen y PanelVideo (V-07). Aparte de los componentes (PanelImagenVideo.comun.jsx)
// para que el refresco rápido de Vite funcione.

import { useEffect, useState } from 'react'
import { listarModelosVision } from '../api/cliente'
import { obtenerStream } from '../flujos/medios'
import { porcentaje } from '../utilidades/formato'
import { avisoSinModelos, crearCancelable, modeloInicial } from './PanelVideo.logica'

const CALIDAD_JPEG = 0.9

/** Mensaje de un error de la API (o de otro tipo) para mostrar en el panel. */
export const mensajeError = (error) => error?.mensaje ?? error?.message ?? String(error)

/** `crearCancelable()` del panel, que se cancela al desmontarlo. */
export function useCancelable() {
  const [cancelable] = useState(crearCancelable)
  useEffect(() => () => cancelable.cancelar(), [cancelable])
  return cancelable
}

/** `GET /api/vision/modelos` y el modelo elegido (empieza en el predeterminado o, sin él, en el primero disponible). */
export function useModelosVision() {
  const [catalogo, setCatalogo] = useState(null)
  const [error, setError] = useState(null)
  const [modelo, setModelo] = useState(null)

  useEffect(() => {
    let vigente = true
    listarModelosVision().then(
      (respuesta) => {
        if (!vigente) return
        setCatalogo(respuesta)
        setModelo((actual) => actual ?? modeloInicial(respuesta))
      },
      (motivo) => vigente && setError(mensajeError(motivo)),
    )
    return () => {
      vigente = false
    }
  }, [])

  const disponibles = catalogo?.modelos.filter((info) => info.disponible) ?? []
  return { catalogo, disponibles, error, aviso: avisoSinModelos(catalogo), modelo, setModelo }
}

/**
 * Conecta el stream de la cámara de la sesión a `videoRef` mientras `activa`. No lo libera al terminar: es el mismo
 * que usa el modo Asistente (flujos/medios.js), que sigue montado aunque esté oculto.
 */
export function useCamaraCompartida(videoRef, activa) {
  const [error, setError] = useState(null)
  useEffect(() => {
    if (!activa) return undefined
    let vigente = true
    const video = videoRef.current
    obtenerStream('video').then(
      (stream) => {
        if (!vigente || !video) return
        video.srcObject = stream
        video.play().catch(() => {})
        setError(null)
      },
      (motivo) => vigente && setError(mensajeError(motivo)),
    )
    return () => {
      vigente = false
      if (video) video.srcObject = null
    }
  }, [activa, videoRef])
  return error
}

/** El cuadro actual de un `<video>` como Blob JPEG (o null si aún no hay imagen). */
export function capturarCuadro(video, lienzo = document.createElement('canvas')) {
  if (!video?.videoWidth) return Promise.resolve(null)
  lienzo.width = video.videoWidth
  lienzo.height = video.videoHeight
  lienzo.getContext('2d').drawImage(video, 0, 0)
  return new Promise((resolver) => lienzo.toBlob(resolver, 'image/jpeg', CALIDAD_JPEG))
}

export const etiquetaClase = (clase, confianza) =>
  clase == null ? null : `${clase.toUpperCase()} · ${porcentaje(confianza)} %`

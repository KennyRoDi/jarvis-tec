// Aviso (toast) de errores en la zona del núcleo; se cierra solo a los DURACION_AVISO_MS (SPEC §6).

import { useEffect } from 'react'
import { DURACION_AVISO_MS } from '../../configuracion'
import { useStore } from '../../estado/store'
import ESTILOS from './Aviso.module.css'

export function Aviso() {
  const aviso = useStore((estado) => estado.aviso)
  const cerrarAviso = useStore((estado) => estado.cerrarAviso)

  useEffect(() => {
    if (!aviso) return undefined
    const temporizador = setTimeout(() => cerrarAviso(aviso.id), DURACION_AVISO_MS)
    return () => clearTimeout(temporizador)
  }, [aviso, cerrarAviso])

  if (!aviso) return null
  return (
    <div key={aviso.id} className={ESTILOS.aviso} data-tono={aviso.tono} role="alert">
      <span className={ESTILOS.icono} aria-hidden="true">
        <span className={ESTILOS.signo}>!</span>
      </span>
      <span className={ESTILOS.texto}>{aviso.texto}</span>
      <button type="button" className={ESTILOS.cerrar} onClick={() => cerrarAviso(aviso.id)} aria-label="Cerrar aviso">
        ×
      </button>
    </div>
  )
}

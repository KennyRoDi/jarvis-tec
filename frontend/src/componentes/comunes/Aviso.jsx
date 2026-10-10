// Aviso (toast) de errores en la zona del núcleo; se cierra solo a los DURACION_AVISO_MS (SPEC §6).

import { useEffect } from 'react'
import { DURACION_AVISO_MS } from '../../configuracion'
import { useStore } from '../../estado/store'
import estilos from './Aviso.module.css'

export function Aviso() {
  const aviso = useStore((s) => s.aviso)
  const cerrarAviso = useStore((s) => s.cerrarAviso)

  useEffect(() => {
    if (!aviso) return undefined
    const temporizador = setTimeout(() => cerrarAviso(aviso.id), DURACION_AVISO_MS)
    return () => clearTimeout(temporizador)
  }, [aviso, cerrarAviso])

  if (!aviso) return null
  return (
    <div key={aviso.id} className={estilos.aviso} data-tono={aviso.tono} role="alert">
      <span className={estilos.icono} aria-hidden="true">
        <span className={estilos.signo}>!</span>
      </span>
      <span className={estilos.texto}>{aviso.texto}</span>
      <button type="button" className={estilos.cerrar} onClick={() => cerrarAviso(aviso.id)} aria-label="Cerrar aviso">
        ×
      </button>
    </div>
  )
}

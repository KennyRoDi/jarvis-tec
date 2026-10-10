// Pie del núcleo: nombre, estado actual y lo que JARVIS dice (o una indicación según el estado).

import { ESTADOS, ROTULOS } from '../../estado/maquinaNucleo'
import { CONEXION, useStore } from '../../estado/store'
import estilos from './PieNucleo.module.css'

const AYUDA_REPOSO = import.meta.env.DEV
  ? 'Mantén el micrófono o escribe un comando. Teclas 1–4 alternan el estado del núcleo.'
  : 'Mantén el micrófono o escribe un comando.'

function indicacion(nucleo, desconectada) {
  if (nucleo === ESTADOS.ESCUCHANDO) return 'Te escucho…'
  if (nucleo === ESTADOS.PENSANDO) return 'Analizando la solicitud…'
  if (desconectada) return 'Los modelos no estarán disponibles hasta recuperar la conexión.'
  return AYUDA_REPOSO
}

export function PieNucleo() {
  const nucleo = useStore((s) => s.nucleo)
  const habla = useStore((s) => s.habla)
  const desconectada = useStore((s) => s.conexion === CONEXION.DESCONECTADA)
  const { etiqueta, descripcion } = ROTULOS[nucleo]
  const hablando = nucleo === ESTADOS.HABLANDO && habla

  return (
    <div className={estilos.pie}>
      <div className={estilos.nombre}>JARVISTEC</div>
      <div className={estilos.estado}>
        <span className={estilos.punto} aria-hidden="true" />
        <span className={estilos.etiqueta}>{etiqueta}</span>
        <span className={estilos.descripcion}>· {descripcion}</span>
      </div>
      <p className={estilos.voz} data-hablando={Boolean(hablando)} aria-live="polite">
        {hablando ? habla : indicacion(nucleo, desconectada)}
      </p>
    </div>
  )
}

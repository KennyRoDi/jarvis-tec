// Pie del núcleo: nombre, estado actual y lo que JARVIS dice (o una indicación según el estado).

import { ESTADOS, ROTULOS } from '../../estado/maquinaNucleo'
import { CONEXION, useStore } from '../../estado/store'
import ESTILOS from './PieNucleo.module.css'

function indicacion(nucleo, desconectada) {
  if (nucleo === ESTADOS.APAGADO || nucleo === ESTADOS.ARRANCANDO) return 'Iniciando sistemas…'
  if (nucleo === ESTADOS.ESCUCHANDO) return 'Te escucho…'
  if (nucleo === ESTADOS.PENSANDO) return 'Analizando la solicitud…'
  if (desconectada) return 'Los modelos no estarán disponibles hasta recuperar la conexión.'
  return 'Mantén el micrófono o escribe un comando.'
}

export function PieNucleo() {
  const nucleo = useStore((estado) => estado.nucleo)
  const habla = useStore((estado) => estado.habla)
  const desconectada = useStore((estado) => estado.conexion === CONEXION.DESCONECTADA)
  const { etiqueta, descripcion } = ROTULOS[nucleo]
  const hablando = nucleo === ESTADOS.HABLANDO && habla

  return (
    <div className={ESTILOS.pie} data-despliegue="4">
      <div className={ESTILOS.nombre}>JARVISTEC</div>
      <div className={ESTILOS.estado}>
        <span className={ESTILOS.punto} aria-hidden="true" />
        <span className={ESTILOS.etiqueta}>{etiqueta}</span>
        <span className={ESTILOS.descripcion}>· {descripcion}</span>
      </div>
      <p className={ESTILOS.voz} data-hablando={Boolean(hablando)} aria-live="polite">
        {hablando ? habla : indicacion(nucleo, desconectada)}
      </p>
    </div>
  )
}

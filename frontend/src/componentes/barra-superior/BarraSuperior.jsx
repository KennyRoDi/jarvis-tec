// Barra superior: marca, indicadores API / CÁM / MIC, versión y reloj.

import { CONEXION, useStore } from '../../estado/store'
import { ESTADOS } from '../../estado/maquinaNucleo'
import { useReloj } from '../../hooks/useReloj'
import { formatearHora } from '../../utilidades/formato'
import { Indicador } from '../comunes/Indicador'
import ESTILOS from './BarraSuperior.module.css'

const TONO_PERMISO = { concedido: 'cian', denegado: 'ambar', no_encontrado: 'ambar', pendiente: 'apagado' }

export function BarraSuperior() {
  const ahora = useReloj()
  const conexion = useStore((estado) => estado.conexion)
  const version = useStore((estado) => estado.version)
  const permisoCamara = useStore((estado) => estado.camara.permiso)
  const permisoMic = useStore((estado) => estado.microfono.permiso)
  const escuchando = useStore((estado) => estado.nucleo === ESTADOS.ESCUCHANDO)

  const api = {
    [CONEXION.EN_LINEA]: { tono: 'cian', texto: 'EN LÍNEA' },
    [CONEXION.DESCONECTADA]: { tono: 'rojo', texto: 'DESCONECTADA' },
    [CONEXION.PENDIENTE]: { tono: 'apagado', texto: 'CONECTANDO' },
  }[conexion]
  const indicadorMicrofono = escuchando
    ? { tono: 'ambar', texto: 'ACTIVO' }
    : { tono: TONO_PERMISO[permisoMic], texto: permisoMic === 'denegado' ? 'DENEGADO' : 'LISTO' }

  return (
    <header className={ESTILOS.barra} data-despliegue="9">
      <div className={ESTILOS.grupo}>
        <span className={ESTILOS.rombo} aria-hidden="true" />
        <span className={ESTILOS.marca}>JARVISTEC</span>
        <span>// TEC COSTA RICA</span>
      </div>
      <div className={`${ESTILOS.grupo} ${ESTILOS.derecha}`}>
        <Indicador nombre="API" tono={api.tono} texto={api.texto} />
        <Indicador nombre="CÁM" tono={TONO_PERMISO[permisoCamara]} />
        <Indicador nombre="MIC" tono={indicadorMicrofono.tono} texto={indicadorMicrofono.texto} />
        {version && <span>v{version}</span>}
        <time className={ESTILOS.reloj}>{formatearHora(ahora)}</time>
      </div>
    </header>
  )
}

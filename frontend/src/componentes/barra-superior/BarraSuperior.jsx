// Barra superior: marca, enlaces de desarrollo, indicadores API / CÁM / MIC, versión y reloj.

import { CONEXION, useStore } from '../../estado/store'
import { ESTADOS } from '../../estado/maquinaNucleo'
import { useReloj } from '../../hooks/useReloj'
import { formatearHora } from '../../utilidades/formato'
import { Indicador } from '../comunes/Indicador'
import estilos from './BarraSuperior.module.css'

const TONO_PERMISO = { concedido: 'cian', denegado: 'ambar', no_encontrado: 'ambar', pendiente: 'apagado' }

export function BarraSuperior() {
  const ahora = useReloj()
  const conexion = useStore((s) => s.conexion)
  const version = useStore((s) => s.version)
  const permisoCamara = useStore((s) => s.camara.permiso)
  const permisoMic = useStore((s) => s.microfono.permiso)
  const escuchando = useStore((s) => s.nucleo === ESTADOS.ESCUCHANDO)

  const api = {
    [CONEXION.EN_LINEA]: { tono: 'cian', texto: 'EN LÍNEA' },
    [CONEXION.DESCONECTADA]: { tono: 'rojo', texto: 'DESCONECTADA' },
    [CONEXION.PENDIENTE]: { tono: 'apagado', texto: 'CONECTANDO' },
  }[conexion]
  const mic = escuchando
    ? { tono: 'ambar', texto: 'ACTIVO' }
    : { tono: TONO_PERMISO[permisoMic], texto: permisoMic === 'denegado' ? 'DENEGADO' : 'LISTO' }

  return (
    <header className={estilos.barra}>
      <div className={estilos.grupo}>
        <span className={estilos.rombo} aria-hidden="true" />
        <span className={estilos.marca}>JARVISTEC</span>
        <span>// TEC COSTA RICA</span>
      </div>
      <div className={`${estilos.grupo} ${estilos.derecha}`}>
        {import.meta.env.DEV && (
          <>
            <a href={`${__RUTA_DISENO__}/Arranque Storyboard.dc.html`} target="_blank" rel="noreferrer">STORYBOARD ↗</a>
            <a href={`${__RUTA_DISENO__}/Estados de Error.dc.html`} target="_blank" rel="noreferrer">ESTADOS ↗</a>
          </>
        )}
        <Indicador nombre="API" tono={api.tono} texto={api.texto} />
        <Indicador nombre="CÁM" tono={TONO_PERMISO[permisoCamara]} />
        <Indicador nombre="MIC" tono={mic.tono} texto={mic.texto} />
        {version && <span>v{version}</span>}
        <time className={estilos.reloj}>{formatearHora(ahora)}</time>
      </div>
    </header>
  )
}

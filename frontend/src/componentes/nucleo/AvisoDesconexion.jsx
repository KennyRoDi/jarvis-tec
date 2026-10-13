// Aviso sobre el núcleo mientras el backend no responde, con la cuenta regresiva real del reintento.

import { CONEXION, useStore } from '../../estado/store'
import { useReloj } from '../../hooks/useReloj'
import ESTILOS from './AvisoDesconexion.module.css'

export function AvisoDesconexion() {
  const desconectada = useStore((estado) => estado.conexion === CONEXION.DESCONECTADA)
  if (!desconectada) return null
  return <Contenido />
}

function Contenido() {
  const ahora = useReloj(250)
  const proximo = useStore((estado) => estado.proximoReintento)
  const segundos = proximo ? Math.max(0, Math.ceil((proximo - ahora.getTime()) / 1000)) : null

  return (
    <div className={ESTILOS.aviso} role="alert">
      <strong className={ESTILOS.titulo}>SIN CONEXIÓN CON EL BACKEND</strong>
      <span className={ESTILOS.detalle}>
        La API REST no responde · {segundos ? `reintentando en ${segundos} s` : 'reintentando…'}
      </span>
    </div>
  )
}

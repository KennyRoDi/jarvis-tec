// Aviso sobre el núcleo mientras el backend no responde, con la cuenta regresiva real del reintento.

import { CONEXION, useStore } from '../../estado/store'
import { useReloj } from '../../hooks/useReloj'
import estilos from './AvisoDesconexion.module.css'

export function AvisoDesconexion() {
  const desconectada = useStore((s) => s.conexion === CONEXION.DESCONECTADA)
  if (!desconectada) return null
  return <Contenido />
}

function Contenido() {
  const ahora = useReloj(250)
  const proximo = useStore((s) => s.proximoReintento)
  const segundos = proximo ? Math.max(0, Math.ceil((proximo - ahora.getTime()) / 1000)) : null

  return (
    <div className={estilos.aviso} role="alert">
      <strong className={estilos.titulo}>SIN CONEXIÓN CON EL BACKEND</strong>
      <span className={estilos.detalle}>
        La API REST no responde · {segundos ? `reintentando en ${segundos} s` : 'reintentando…'}
      </span>
    </div>
  )
}

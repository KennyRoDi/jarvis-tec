// Historial de la sesión (en memoria): hora, comando y resultado corto; las advertencias en ámbar.

import { useStore } from '../../estado/store'
import estilos from './Historial.module.css'

export function Historial() {
  const historial = useStore((s) => s.historial)

  return (
    <>
      <div className={estilos.cabecera}>
        <span>HISTORIAL DE LA SESIÓN</span>
        <span>{historial.length} ENTRADAS</span>
      </div>
      <ol className={estilos.lista}>
        {historial.map((entrada) => (
          <li key={entrada.id} className={estilos.entrada}>
            <span className={estilos.hora}>{entrada.hora}</span>
            <span className={estilos.comando} title={entrada.comando}>
              {entrada.comando}
            </span>
            <span className={estilos.resultado} data-aviso={entrada.aviso}>
              {entrada.resultado}
            </span>
          </li>
        ))}
      </ol>
    </>
  )
}

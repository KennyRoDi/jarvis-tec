// Historial de la sesión (en memoria): hora, comando y resultado corto; las advertencias en ámbar.

import { useStore } from '../../estado/store'
import ESTILOS from './Historial.module.css'

export function Historial() {
  const historial = useStore((estado) => estado.historial)

  return (
    <>
      <div className={ESTILOS.cabecera}>
        <span>HISTORIAL DE LA SESIÓN</span>
        <span>{historial.length} ENTRADAS</span>
      </div>
      <ol className={ESTILOS.lista}>
        {historial.map((entrada) => (
          <li key={entrada.id} className={ESTILOS.entrada}>
            <span className={ESTILOS.hora}>{entrada.hora}</span>
            <span className={ESTILOS.comando} title={entrada.comando}>
              {entrada.comando}
            </span>
            <span className={ESTILOS.resultado} data-aviso={entrada.aviso}>
              {entrada.resultado}
            </span>
          </li>
        ))}
      </ol>
    </>
  )
}

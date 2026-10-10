// Tarjeta de un modelo: número, nombre, estado y tipo. Las pendientes van en ámbar.
// `children` (p. ej. las métricas) solo se muestra en la tarjeta seleccionada.

import { etiquetaTipo, numeroModelo } from '../../utilidades/formato'
import estilos from './TarjetaModelo.module.css'

export function TarjetaModelo({ modelo, seleccionado, alSeleccionar, children }) {
  return (
    <button
      type="button"
      className={estilos.tarjeta}
      data-seleccionado={seleccionado}
      data-pendiente={!modelo.entrenado}
      aria-pressed={seleccionado}
      onClick={alSeleccionar}
    >
      <span className={estilos.fila}>
        <span className={estilos.numero}>{numeroModelo(modelo.id)}</span>
        <span className={estilos.nombre} title={modelo.nombre}>
          {modelo.nombre}
        </span>
        <span className={estilos.estado}>{modelo.entrenado ? 'ENTRENADO' : 'PENDIENTE'}</span>
      </span>
      <span className={estilos.tipo}>{etiquetaTipo(modelo.tipo)}</span>
      {seleccionado && children}
    </button>
  )
}

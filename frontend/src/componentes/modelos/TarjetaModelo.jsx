// Tarjeta de un modelo: número, nombre, estado y tipo. Las pendientes van en ámbar.
// `children` (p. ej. las métricas) solo se muestra en la tarjeta seleccionada.

import { etiquetaTipo, numeroModelo } from '../../utilidades/formato'
import ESTILOS from './TarjetaModelo.module.css'

export function TarjetaModelo({ modelo, seleccionado, alSeleccionar, children }) {
  return (
    <button
      type="button"
      className={ESTILOS.tarjeta}
      data-seleccionado={seleccionado}
      data-pendiente={!modelo.entrenado}
      aria-pressed={seleccionado}
      onClick={alSeleccionar}
    >
      <span className={ESTILOS.fila}>
        <span className={ESTILOS.numero}>{numeroModelo(modelo.id)}</span>
        <span className={ESTILOS.nombre} title={modelo.nombre}>
          {modelo.nombre}
        </span>
        <span className={ESTILOS.estado}>{modelo.entrenado ? 'ENTRENADO' : 'PENDIENTE'}</span>
      </span>
      <span className={ESTILOS.tipo}>{etiquetaTipo(modelo.tipo)}</span>
      {seleccionado && children}
    </button>
  )
}

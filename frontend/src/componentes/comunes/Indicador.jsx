// Punto luminoso de estado con rótulo opcional (barra superior). `tono`: cian, ambar o rojo.

import ESTILOS from './Indicador.module.css'

export function Indicador({ nombre, tono = 'cian', texto }) {
  return (
    <span className={`${ESTILOS.indicador} ${ESTILOS[tono]}`}>
      <span className={ESTILOS.nombre}>{nombre}</span>
      <span className={ESTILOS.punto} aria-hidden="true" />
      {texto && <span className={ESTILOS.texto}>{texto}</span>}
    </span>
  )
}

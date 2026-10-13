// Punto luminoso de estado con rótulo opcional (barra superior). `tono`: cian, ambar o rojo.

import estilos from './Indicador.module.css'

export function Indicador({ nombre, tono = 'cian', texto }) {
  return (
    <span className={`${estilos.indicador} ${estilos[tono]}`}>
      <span className={estilos.nombre}>{nombre}</span>
      <span className={estilos.punto} aria-hidden="true" />
      {texto && <span className={estilos.texto}>{texto}</span>}
    </span>
  )
}

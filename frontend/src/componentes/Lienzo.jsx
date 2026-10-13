// Contenedor de la pantalla: ocupa toda la ventana con la rejilla fluida de las zonas (SPEC, zonas).

import estilos from './Lienzo.module.css'

export function Lienzo({ children }) {
  return (
    <div className={estilos.lienzo}>
      {children}
      <div className={estilos.barrido} aria-hidden="true" />
    </div>
  )
}

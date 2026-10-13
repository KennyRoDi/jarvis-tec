// Contenedor de la pantalla: ocupa toda la ventana con la rejilla fluida de las zonas (SPEC, zonas).

import ESTILOS from './Lienzo.module.css'

export function Lienzo({ children }) {
  return (
    <div className={ESTILOS.lienzo}>
      {children}
      <div className={ESTILOS.barrido} aria-hidden="true" />
    </div>
  )
}

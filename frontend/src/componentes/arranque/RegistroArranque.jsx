// Contenedor del registro de arranque. Las líneas las escribe la animación directamente en el DOM (tecleo por
// cuadro, con las clases de RegistroArranque.module.css); este componente solo aporta el contenedor.

import ESTILOS from './RegistroArranque.module.css'

export function RegistroArranque({ ref }) {
  return <div ref={ref} className={ESTILOS.registro} role="log" aria-live="polite" aria-label="Registro de arranque" />
}

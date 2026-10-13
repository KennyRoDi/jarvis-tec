// Pantalla de encendido (SPEC §3, antes de 0 s): botón de power dentro de un anillo de marcas que pulsa con
// periodo de 2.4 s. El clic es el gesto que desbloquea el AudioContext y arranca la secuencia.

import { useStore } from '../../estado/store'
import ESTILOS from './BotonEncendido.module.css'

export function BotonEncendido({ alEncender }) {
  const version = useStore((estado) => estado.version)

  return (
    <div className={ESTILOS.pantalla}>
      <button type="button" className={ESTILOS.boton} onClick={alEncender} aria-label="Iniciar JarvisTEC" autoFocus>
        <span className={ESTILOS.marcasMenores} aria-hidden="true" />
        <span className={ESTILOS.marcasMayores} aria-hidden="true" />
        <span className={ESTILOS.anilloInterior} aria-hidden="true" />
        <span className={ESTILOS.nucleo} aria-hidden="true">
          <span className={ESTILOS.icono}>
            <span className={ESTILOS.arco} />
            <span className={ESTILOS.barra} />
          </span>
        </span>
      </button>
      <div className={ESTILOS.titulo}>INICIAR JARVISTEC</div>
      <div className={ESTILOS.ayuda}>HAZ CLIC PARA ENCENDER{version ? ` · v${version}` : ''}</div>
    </div>
  )
}

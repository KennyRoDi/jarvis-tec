// Pantalla de encendido (SPEC §3, antes de 0 s): botón de power dentro de un anillo de marcas que pulsa con
// periodo de 2.4 s. El clic es el gesto que desbloquea el AudioContext y arranca la secuencia.

import { useStore } from '../../estado/store'
import estilos from './BotonEncendido.module.css'

export function BotonEncendido({ alEncender }) {
  const version = useStore((s) => s.version)

  return (
    <div className={estilos.pantalla}>
      <button type="button" className={estilos.boton} onClick={alEncender} aria-label="Iniciar JarvisTEC" autoFocus>
        <span className={estilos.marcasMenores} aria-hidden="true" />
        <span className={estilos.marcasMayores} aria-hidden="true" />
        <span className={estilos.anilloInterior} aria-hidden="true" />
        <span className={estilos.nucleo} aria-hidden="true">
          <span className={estilos.icono}>
            <span className={estilos.arco} />
            <span className={estilos.barra} />
          </span>
        </span>
      </button>
      <div className={estilos.titulo}>INICIAR JARVISTEC</div>
      <div className={estilos.ayuda}>HAZ CLIC PARA ENCENDER{version ? ` · v${version}` : ''}</div>
    </div>
  )
}

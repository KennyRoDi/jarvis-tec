// Botón «mantén para hablar» con su rótulo. La grabación se conecta en la fase de flujos.

import { ESTADOS } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import estilos from './BotonMicrofono.module.css'

export function BotonMicrofono() {
  const escuchando = useStore((s) => s.nucleo === ESTADOS.ESCUCHANDO)
  const denegado = useStore((s) => s.microfono.permiso === 'denegado')

  const rotulo = denegado ? 'MICRÓFONO DENEGADO' : escuchando ? 'ESCUCHANDO…' : 'MANTÉN PARA HABLAR'
  const ayuda = denegado ? 'USA EL TECLADO' : escuchando ? 'SUELTA PARA ENVIAR' : 'PULSA Y SOSTÉN EL BOTÓN'

  return (
    <>
      <div className={estilos.anillo}>
        <button
          type="button"
          className={estilos.boton}
          data-activo={escuchando}
          disabled={denegado}
          aria-label="Mantén presionado para hablar"
        >
          <span className={estilos.capsula} />
          <span className={estilos.soporte} />
          <span className={estilos.pie} />
        </button>
      </div>
      <div className={estilos.texto}>
        <span className={estilos.rotulo}>{rotulo}</span>
        <span className={estilos.ayuda}>{ayuda}</span>
      </div>
    </>
  )
}

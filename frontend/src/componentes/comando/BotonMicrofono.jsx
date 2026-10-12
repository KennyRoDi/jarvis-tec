// Botón «mantén para hablar» (SPEC §4, micrófono): pulsar y sostener el botón, o la barra Espacio fuera de los
// campos de texto. Deshabilitado en `pensando`; si JARVIS habla, pulsar lo interrumpe y empieza a grabar.

import { useEffect } from 'react'
import { aceptaEntrada, ESTADOS } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import { empezarEscucha, terminarEscucha } from '../../flujos/comando'
import estilos from './BotonMicrofono.module.css'

const enCampoDeTexto = (elemento) =>
  elemento instanceof HTMLElement && (elemento.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(elemento.tagName))

/** Barra Espacio sostenida = mantener el botón (solo si el foco no está en un campo). */
function useEspacioParaHablar() {
  useEffect(() => {
    let sostenido = false
    const alBajar = (evento) => {
      if (evento.code !== 'Space' || evento.repeat || enCampoDeTexto(evento.target)) return
      evento.preventDefault()
      sostenido = true
      empezarEscucha()
    }
    const alSubir = (evento) => {
      if (evento.code !== 'Space' || !sostenido) return
      evento.preventDefault()
      sostenido = false
      terminarEscucha()
    }
    const alPerderFoco = () => {
      if (!sostenido) return
      sostenido = false
      terminarEscucha()
    }
    window.addEventListener('keydown', alBajar)
    window.addEventListener('keyup', alSubir)
    window.addEventListener('blur', alPerderFoco)
    return () => {
      window.removeEventListener('keydown', alBajar)
      window.removeEventListener('keyup', alSubir)
      window.removeEventListener('blur', alPerderFoco)
    }
  }, [])
}

export function BotonMicrofono() {
  const escuchando = useStore((s) => s.nucleo === ESTADOS.ESCUCHANDO)
  const disponible = useStore((s) => aceptaEntrada(s.nucleo) || s.nucleo === ESTADOS.ESCUCHANDO)
  const denegado = useStore((s) => s.microfono.permiso === 'denegado')
  useEspacioParaHablar()

  const rotulo = denegado ? 'MICRÓFONO DENEGADO' : escuchando ? 'ESCUCHANDO…' : 'MANTÉN PARA HABLAR'
  const ayuda = denegado ? 'USA EL TECLADO' : escuchando ? 'SUELTA PARA ENVIAR' : 'PULSA Y SOSTÉN EL BOTÓN O ESPACIO'

  const pulsar = (evento) => {
    if (evento.button !== 0) return
    evento.currentTarget.setPointerCapture?.(evento.pointerId)
    empezarEscucha()
  }

  return (
    <>
      <div className={estilos.anillo}>
        <button
          type="button"
          className={estilos.boton}
          data-activo={escuchando}
          disabled={denegado || !disponible}
          aria-label="Mantén presionado para hablar"
          aria-pressed={escuchando}
          onPointerDown={pulsar}
          onPointerUp={terminarEscucha}
          onPointerCancel={terminarEscucha}
          onContextMenu={(evento) => evento.preventDefault()}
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

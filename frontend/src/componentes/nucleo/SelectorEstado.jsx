// Solo desarrollo (SPEC §10): botones y teclas 1–4 para forzar el estado del núcleo.

import { useEffect } from 'react'
import { ESTADOS, ROTULOS } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import estilos from './SelectorEstado.module.css'

const OPCIONES = [ESTADOS.REPOSO, ESTADOS.ESCUCHANDO, ESTADOS.PENSANDO, ESTADOS.HABLANDO]
const SIMULACION_VOZ = 'Simulación de voz: así se mueve el núcleo mientras JarvisTEC responde.'

function forzar(estado) {
  const { forzarNucleo, setHabla } = useStore.getState()
  forzarNucleo(estado)
  setHabla(estado === ESTADOS.HABLANDO ? SIMULACION_VOZ : '')
}

export function SelectorEstado() {
  const nucleo = useStore((s) => s.nucleo)

  useEffect(() => {
    function alTeclear(evento) {
      if (evento.target instanceof HTMLElement && evento.target.closest('input, select, textarea')) return
      const indice = ['1', '2', '3', '4'].indexOf(evento.key)
      if (indice >= 0) forzar(OPCIONES[indice])
    }
    window.addEventListener('keydown', alTeclear)
    return () => window.removeEventListener('keydown', alTeclear)
  }, [])

  return (
    <div className={estilos.selector}>
      {OPCIONES.map((estado, i) => (
        <button
          key={estado}
          type="button"
          className={estilos.opcion}
          aria-pressed={nucleo === estado}
          onClick={() => forzar(estado)}
        >
          <span className={estilos.tecla}>{i + 1}</span>
          {ROTULOS[estado].etiqueta}
        </button>
      ))}
    </div>
  )
}

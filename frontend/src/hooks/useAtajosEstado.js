// Solo desarrollo (SPEC §10): las teclas 1–4 fuerzan el estado del núcleo. Atajo invisible, sin nada en pantalla.

import { useEffect } from 'react'
import { ESTADOS } from '../estado/maquinaNucleo'
import { useStore } from '../estado/store'

const POR_TECLA = { 1: ESTADOS.REPOSO, 2: ESTADOS.ESCUCHANDO, 3: ESTADOS.PENSANDO, 4: ESTADOS.HABLANDO }
const SIMULACION_VOZ = 'Simulación de voz: así se mueve el núcleo mientras JarvisTEC responde.'

export function useAtajosEstado() {
  useEffect(() => {
    if (!import.meta.env.DEV) return
    function alTeclear(evento) {
      if (evento.target instanceof HTMLElement && evento.target.closest('input, select, textarea')) return
      const estado = POR_TECLA[evento.key]
      if (!estado) return
      const { forzarNucleo, setHabla } = useStore.getState()
      forzarNucleo(estado)
      setHabla(estado === ESTADOS.HABLANDO ? SIMULACION_VOZ : '')
    }
    window.addEventListener('keydown', alTeclear)
    return () => window.removeEventListener('keydown', alTeclear)
  }, [])
}

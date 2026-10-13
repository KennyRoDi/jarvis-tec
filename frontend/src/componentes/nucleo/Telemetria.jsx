// Telemetría en las esquinas inferiores del núcleo: valores medidos y constantes del motor (SPEC §8).
// El nivel de audio se muestrea 4 veces por segundo (no por cuadro) para no re-renderizar a 60 fps.

import { useEffect, useState } from 'react'
import { leerNivel } from '../../audio/fuenteNivel'
import { useStore } from '../../estado/store'
import { ANILLOS, PARTICULAS } from './parametrosNucleo'
import ESTILOS from './Telemetria.module.css'

const MUESTREO_NIVEL_MS = 250

function useNivel() {
  const [nivel, setNivel] = useState(null)
  useEffect(() => {
    const id = setInterval(() => setNivel(leerNivel()), MUESTREO_NIVEL_MS)
    return () => clearInterval(id)
  }, [])
  return nivel
}

export function Telemetria() {
  const latencia = useStore((estado) => estado.latenciaMs)
  const nivel = useNivel()

  return (
    <>
      <div className={`${ESTILOS.bloque} ${ESTILOS.izquierda}`} data-despliegue="1">
        NIVEL {nivel == null ? '—' : nivel.toFixed(2)}
        <br />
        LAT {latencia == null ? '—' : `${latencia} ms`}
      </div>
      <div className={`${ESTILOS.bloque} ${ESTILOS.derecha}`} data-despliegue="2">
        PARTÍCULAS {PARTICULAS}
        <br />
        ANILLOS {String(ANILLOS).padStart(2, '0')}
      </div>
    </>
  )
}

// Telemetría en las esquinas inferiores del núcleo: valores medidos y constantes del motor (SPEC §8).

import { useStore } from '../../estado/store'
import { ANILLOS, PARTICULAS } from './parametrosNucleo'
import estilos from './Telemetria.module.css'

export function Telemetria() {
  const latencia = useStore((s) => s.latenciaMs)

  return (
    <>
      <div className={`${estilos.bloque} ${estilos.izquierda}`}>
        NIVEL —
        <br />
        LAT {latencia == null ? '—' : `${latencia} ms`}
      </div>
      <div className={`${estilos.bloque} ${estilos.derecha}`}>
        PARTÍCULAS {PARTICULAS}
        <br />
        ANILLOS {String(ANILLOS).padStart(2, '0')}
      </div>
    </>
  )
}

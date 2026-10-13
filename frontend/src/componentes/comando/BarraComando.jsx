// Barra de comando: micrófono, campo de texto y la última transcripción con su confianza.

import { useState } from 'react'
import { useStore } from '../../estado/store'
import { Panel } from '../comunes/Panel'
import { BotonMicrofono } from './BotonMicrofono'
import estilos from './BarraComando.module.css'

export function BarraComando() {
  const [comando, setComando] = useState('')
  const transcripcion = useStore((s) => s.transcripcion)
  const confianza = transcripcion?.confianza ?? null

  return (
    <Panel corte="c" interiorClassName={estilos.interior} data-despliegue="10">
      <BotonMicrofono />
      <span className={estilos.separador} aria-hidden="true" />
      <label className={estilos.campo}>
        <span className={estilos.prompt} aria-hidden="true">›</span>
        <input
          className={estilos.entrada}
          value={comando}
          onChange={(e) => setComando(e.target.value)}
          placeholder="Escribe un comando… ej. JarvisTEC precio del bitcoin para mañana"
          aria-label="Comando"
        />
        <span className={estilos.tecla}>ENTER ↵</span>
      </label>
      <span className={estilos.separador} aria-hidden="true" />
      <div className={estilos.transcripcion}>
        <div className={estilos.transcripcionCabecera}>
          <span>TRANSCRIPCIÓN</span>
          <span>
            CONFIANZA <span className={estilos.valor}>{confianza == null ? '—' : `${Math.round(confianza * 100)}%`}</span>
          </span>
        </div>
        <div className={estilos.transcripcionTexto} title={transcripcion?.texto}>
          “{transcripcion?.texto ?? '…'}”
        </div>
        <div className={estilos.pista}>
          <div className={estilos.barra} style={{ width: `${(confianza ?? 0) * 100}%` }} />
        </div>
      </div>
    </Panel>
  )
}

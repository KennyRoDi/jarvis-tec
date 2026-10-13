// Barra de comando: micrófono, campo de texto (Enter = mismo flujo que la voz, SPEC §8 flujo 3) y la última
// transcripción con su confianza («—» si el comando fue escrito).

import { aceptaEntrada } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import { enviarTexto } from '../../flujos/comando'
import { Panel } from '../comunes/Panel'
import { BotonMicrofono } from './BotonMicrofono'
import ESTILOS from './BarraComando.module.css'

export function BarraComando() {
  const comando = useStore((estado) => estado.comandoBorrador)
  const setComando = useStore((estado) => estado.setComandoBorrador)
  const transcripcion = useStore((estado) => estado.transcripcion)
  const ocupado = useStore((estado) => !aceptaEntrada(estado.nucleo))
  const confianza = transcripcion?.confianza ?? null

  async function alEnviar(evento) {
    evento.preventDefault()
    if (ocupado) return
    const texto = comando
    setComando('')
    if (!(await enviarTexto(texto))) setComando(texto)
  }

  return (
    <Panel corte="c" interiorClassName={ESTILOS.interior} data-despliegue="10">
      <BotonMicrofono />
      <span className={ESTILOS.separador} aria-hidden="true" />
      <form className={ESTILOS.campo} onSubmit={alEnviar}>
        <span className={ESTILOS.prompt} aria-hidden="true">›</span>
        <input
          id="campo-comando"
          className={ESTILOS.entrada}
          value={comando}
          onChange={(evento) => setComando(evento.target.value)}
          placeholder="Escribe un comando… ej. JarvisTEC precio del bitcoin para mañana"
          aria-label="Comando"
          autoComplete="off"
        />
        <button type="submit" className={ESTILOS.tecla} disabled={ocupado || !comando.trim()}>
          ENTER ↵
        </button>
      </form>
      <span className={ESTILOS.separador} aria-hidden="true" />
      <div className={ESTILOS.transcripcion}>
        <div className={ESTILOS.transcripcionCabecera}>
          <span>TRANSCRIPCIÓN</span>
          <span>
            CONFIANZA <span className={ESTILOS.valor}>{confianza == null ? '—' : `${Math.round(confianza * 100)}%`}</span>
          </span>
        </div>
        <div className={ESTILOS.transcripcionTexto} title={transcripcion?.texto}>
          “{transcripcion?.texto || '…'}”
        </div>
        <div className={ESTILOS.pista}>
          <div className={ESTILOS.barra} style={{ width: `${(confianza ?? 0) * 100}%` }} />
        </div>
      </div>
    </Panel>
  )
}

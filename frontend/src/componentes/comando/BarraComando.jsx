// Barra de comando: micrófono, campo de texto (Enter = mismo flujo que la voz, SPEC §8 flujo 3) y la última
// transcripción con su confianza («—» si el comando fue escrito).

import { aceptaEntrada } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import { enviarTexto } from '../../flujos/comando'
import { Panel } from '../comunes/Panel'
import { BotonMicrofono } from './BotonMicrofono'
import estilos from './BarraComando.module.css'

export function BarraComando() {
  const comando = useStore((s) => s.comandoBorrador)
  const setComando = useStore((s) => s.setComandoBorrador)
  const transcripcion = useStore((s) => s.transcripcion)
  const ocupado = useStore((s) => !aceptaEntrada(s.nucleo))
  const confianza = transcripcion?.confianza ?? null

  async function alEnviar(evento) {
    evento.preventDefault()
    if (ocupado) return
    const texto = comando
    setComando('')
    if (!(await enviarTexto(texto))) setComando(texto)
  }

  return (
    <Panel corte="c" interiorClassName={estilos.interior} data-despliegue="10">
      <BotonMicrofono />
      <span className={estilos.separador} aria-hidden="true" />
      <form className={estilos.campo} onSubmit={alEnviar}>
        <span className={estilos.prompt} aria-hidden="true">›</span>
        <input
          id="campo-comando"
          className={estilos.entrada}
          value={comando}
          onChange={(e) => setComando(e.target.value)}
          placeholder="Escribe un comando… ej. JarvisTEC precio del bitcoin para mañana"
          aria-label="Comando"
          autoComplete="off"
        />
        <button type="submit" className={estilos.tecla} disabled={ocupado || !comando.trim()}>
          ENTER ↵
        </button>
      </form>
      <span className={estilos.separador} aria-hidden="true" />
      <div className={estilos.transcripcion}>
        <div className={estilos.transcripcionCabecera}>
          <span>TRANSCRIPCIÓN</span>
          <span>
            CONFIANZA <span className={estilos.valor}>{confianza == null ? '—' : `${Math.round(confianza * 100)}%`}</span>
          </span>
        </div>
        <div className={estilos.transcripcionTexto} title={transcripcion?.texto}>
          “{transcripcion?.texto || '…'}”
        </div>
        <div className={estilos.pista}>
          <div className={estilos.barra} style={{ width: `${(confianza ?? 0) * 100}%` }} />
        </div>
      </div>
    </Panel>
  )
}

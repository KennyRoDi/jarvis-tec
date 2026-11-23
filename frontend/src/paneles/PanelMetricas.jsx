// Modo «métricas» (Etapa 2, A-07; Dev 2). Muestra en vivo GET /api/metricas/latencia: lo que tardó cada
// inferencia en el servidor desde que arrancó (últimas 200 por operación y proveedor), con el objetivo del
// enunciado cuando lo hay. Las cifras del paper salen de herramientas/bench/medir_latencia.py (latencia.json).

import { useCallback, useEffect, useState } from 'react'

import { metricasLatencia } from '../api/cliente'
import { Panel } from '../componentes/comunes/Panel'
import { formatoMs } from './PanelAudio.logica'
import { filasDesdeResumen, INTERVALO_MS, totalMediciones } from './PanelMetricas.logica'
import { MODOS } from './modos'
import ESTILOS from './PanelMetricas.module.css'

const MODO = MODOS.find((modo) => modo.id === 'metricas')
const TEXTO_ESTADO = { cumple: 'cumple', revisar: 'revisar', sin_objetivo: '—' }

/** Lee el resumen; si falla, conserva las filas anteriores y solo cambia el error. */
async function leerMetricas() {
  try {
    return { filas: filasDesdeResumen(await metricasLatencia()), error: '', actualizado: new Date() }
  } catch (falla) {
    return { error: falla?.mensaje ?? falla?.message ?? 'No se pudieron leer las métricas.' }
  }
}

export function PanelMetricas() {
  const [lectura, setLectura] = useState({ filas: null, error: '', actualizado: null })
  const [enVivo, setEnVivo] = useState(true)
  const { filas, error, actualizado } = lectura

  const actualizar = useCallback(
    () => leerMetricas().then((nueva) => setLectura((anterior) => ({ ...anterior, ...nueva }))),
    [],
  )

  // Primera lectura al abrir el modo y, en vivo, una cada INTERVALO_MS.
  useEffect(() => {
    const primera = setTimeout(actualizar, 0)
    const periodica = enVivo ? setInterval(actualizar, INTERVALO_MS) : null
    return () => {
      clearTimeout(primera)
      clearInterval(periodica)
    }
  }, [actualizar, enVivo])

  const hora = actualizado?.toLocaleTimeString('es-CR', { hour12: false })
  return (
    <Panel titulo={MODO.etiqueta} meta={hora ? `actualizado ${hora}` : 'cargando…'} className={ESTILOS.panel}>
      <div className={ESTILOS.contenido}>
        <div className={ESTILOS.barra}>
          <p className={ESTILOS.tenue}>
            Latencia de inferencia en este servidor desde que arrancó (sin la subida del archivo). Se actualiza cada{' '}
            {INTERVALO_MS / 1000} s.
          </p>
          <label className={ESTILOS.interruptor}>
            <input type="checkbox" checked={enVivo} onChange={(evento) => setEnVivo(evento.target.checked)} />
            EN VIVO
          </label>
          <button type="button" className={ESTILOS.boton} onClick={actualizar}>ACTUALIZAR</button>
        </div>

        {error && <p className={ESTILOS.error} role="alert">{error}</p>}

        {filas && totalMediciones(filas) === 0 && (
          <p className={ESTILOS.vacio}>
            Sin mediciones todavía. Transcribe un audio (modo Audio) o usa la cámara o la imagen para generar algunas.
          </p>
        )}

        {filas && filas.length > 0 && (
          <div className={ESTILOS.tablaContenedor}>
            <table className={ESTILOS.tabla}>
              <thead>
                <tr>
                  <th>OPERACIÓN</th>
                  <th>PROVEEDOR</th>
                  <th className={ESTILOS.numero}>N</th>
                  <th className={ESTILOS.numero}>MEDIANA</th>
                  <th className={ESTILOS.numero}>P95</th>
                  <th className={ESTILOS.numero}>ÚLTIMA</th>
                  <th>OBJETIVO</th>
                  <th>ESTADO</th>
                </tr>
              </thead>
              <tbody>
                {filas.map((fila) => (
                  <tr key={`${fila.operacion}/${fila.proveedor}`}>
                    <td>
                      {fila.nombre}
                      <span className={ESTILOS.tecnico}>{fila.operacion}</span>
                    </td>
                    <td>{fila.proveedor}</td>
                    <td className={ESTILOS.numero}>{fila.n}</td>
                    <td className={ESTILOS.numero}>{formatoMs(fila.mediana_ms)}</td>
                    <td className={ESTILOS.numero}>{formatoMs(fila.p95_ms)}</td>
                    <td className={ESTILOS.numero}>{formatoMs(fila.ultima_ms)}</td>
                    <td className={ESTILOS.tenue}>{fila.objetivo}</td>
                    <td className={ESTILOS[fila.estado]}>{TEXTO_ESTADO[fila.estado]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <p className={ESTILOS.nota}>
          Las cifras del paper se miden aparte, con las mismas muestras y en el equipo de la demo:{' '}
          <code>python herramientas/bench/medir_latencia.py</code> → <code>herramientas/bench/latencia.json</code>.
        </p>
      </div>
    </Panel>
  )
}

// Modo «audio» (Etapa 2, A-06; Dev 2). Grabar o cargar un audio, transcribirlo con el proveedor activo
// (PROVEEDOR_VOZ: azure, propio o mock) y ver el texto, la latencia, el proveedor y qué comando entendería
// el asistente. «Enviar al asistente» vuelve al modo Asistente y lo ejecuta como un comando escrito.

import { useEffect, useRef, useState } from 'react'

import { infoVoz, interpretarComando, transcribir } from '../api/cliente'
import { LIMITE_MS, iniciarGrabacion } from '../audio/grabadora'
import { Panel } from '../componentes/comunes/Panel'
import { useStore } from '../estado/store'
import { enviarTexto } from '../flujos/comando'
import { obtenerStream, PERMISOS, permisoDesdeError } from '../flujos/medios'
import { MODO_ASISTENTE, MODOS } from './modos'
import {
  agregarAlHistorial, describirInfoVoz, formatoMs, transcribirEInterpretar, validarArchivoAudio,
} from './PanelAudio.logica'
import ESTILOS from './PanelAudio.module.css'

const MODO = MODOS.find((modo) => modo.id === 'audio')
const API = { transcribir, interpretarComando }

export function PanelAudio() {
  const [info, setInfo] = useState(null)
  const [grabando, setGrabando] = useState(false)
  const [segundos, setSegundos] = useState(0)
  const [ocupado, setOcupado] = useState(false)
  const [error, setError] = useState('')
  const [actual, setActual] = useState(null)
  const [historial, setHistorial] = useState([])
  const [urlAudio, setUrlAudio] = useState(null)
  const grabacion = useRef(null)
  const entradaArchivo = useRef(null)

  useEffect(() => {
    infoVoz().then(setInfo, () => setInfo(null))
  }, [])

  useEffect(() => () => urlAudio && URL.revokeObjectURL(urlAudio), [urlAudio])

  useEffect(() => {
    if (!grabando) return undefined
    const inicio = performance.now()
    const reloj = setInterval(() => setSegundos((performance.now() - inicio) / 1000), 100)
    return () => clearInterval(reloj)
  }, [grabando])

  // Al salir del modo con una grabación en curso, se descarta (el micrófono sigue disponible para el asistente).
  useEffect(() => () => grabacion.current?.cancelar(), [])

  async function procesar(audio, origen) {
    setUrlAudio(URL.createObjectURL(audio))
    setOcupado(true)
    setError('')
    try {
      const fila = await transcribirEInterpretar(audio, origen, API)
      setActual(fila)
      setHistorial((anterior) => agregarAlHistorial(anterior, fila))
    } catch (falla) {
      setError(falla?.mensaje ?? falla?.message ?? 'No se pudo transcribir el audio.')
    } finally {
      setOcupado(false)
    }
  }

  async function empezar() {
    setError('')
    try {
      const stream = await obtenerStream('audio')
      useStore.getState().setMicrofono({ permiso: PERMISOS.CONCEDIDO })
      grabacion.current = await iniciarGrabacion(stream, { alLimite: detener })
      setSegundos(0)
      setGrabando(true)
    } catch (falla) {
      const permiso = permisoDesdeError(falla)
      useStore.getState().setMicrofono({ permiso })
      setError(permiso === PERMISOS.DENEGADO ? 'Permiso de micrófono denegado.' : 'No se pudo usar el micrófono.')
    }
  }

  async function detener() {
    const enCurso = grabacion.current
    grabacion.current = null
    setGrabando(false)
    const audio = await enCurso?.detener()
    if (audio) await procesar(audio, 'grabado')
    else setError('La grabación fue demasiado corta.')
  }

  function cargar(evento) {
    const archivo = evento.target.files?.[0]
    evento.target.value = ''
    const motivo = validarArchivoAudio(archivo)
    if (motivo) setError(motivo)
    else procesar(archivo, archivo.name)
  }

  function enviarAlAsistente() {
    useStore.getState().setModo(MODO_ASISTENTE)
    enviarTexto(actual.texto)
  }

  const descripcion = describirInfoVoz(info)
  return (
    <Panel titulo={MODO.etiqueta} meta={`proveedor: ${descripcion.proveedor}`} className={ESTILOS.panel}>
      <div className={ESTILOS.contenido}>
        <section className={ESTILOS.principal}>
          <p className={ESTILOS.tenue}>Modelo propio: {descripcion.modelo}</p>

          <div className={ESTILOS.controles}>
            <button
              type="button"
              className={`${ESTILOS.boton} ${grabando ? ESTILOS.grabando : ''}`}
              onClick={grabando ? detener : empezar}
              disabled={ocupado}
            >
              {grabando ? `DETENER · ${segundos.toFixed(1)} s` : 'GRABAR'}
            </button>
            <button type="button" className={ESTILOS.botonSecundario} onClick={() => entradaArchivo.current?.click()} disabled={grabando || ocupado}>
              CARGAR ARCHIVO
            </button>
            <input ref={entradaArchivo} type="file" accept=".wav,.webm,.ogg,audio/wav,audio/webm,audio/ogg" hidden onChange={cargar} />
          </div>
          <p className={ESTILOS.nota}>
            Hasta {LIMITE_MS / 1000} s y 5 MB. WAV, WebM u OGG.{grabando && ' Pulsa de nuevo para terminar.'}
          </p>

          {ocupado && <p className={ESTILOS.estado}>Transcribiendo…</p>}
          {error && <p className={ESTILOS.error} role="alert">{error}</p>}

          {actual && !ocupado && (
            <div className={ESTILOS.resultado}>
              <p className={ESTILOS.texto}>{actual.texto || '(no se entendió nada)'}</p>
              <dl className={ESTILOS.datos}>
                <dt>Comando</dt>
                <dd className={actual.intencion.reconocido ? ESTILOS.reconocido : ESTILOS.noReconocido}>{actual.intencion.resumen}</dd>
                <dt>Confianza</dt>
                <dd>{actual.texto ? actual.confianza.toFixed(2) : '—'}</dd>
                <dt>Proveedor</dt>
                <dd>{actual.proveedor}</dd>
                <dt>Audio</dt>
                <dd>{actual.duracionS != null ? `${actual.duracionS} s` : '—'}</dd>
                <dt>Latencia</dt>
                <dd>
                  {formatoMs(actual.latenciaServidorMs)} en el servidor · {formatoMs(actual.idaYVueltaMs)} ida y vuelta
                </dd>
              </dl>
              {urlAudio && <audio className={ESTILOS.reproductor} src={urlAudio} controls />}
              <button type="button" className={ESTILOS.boton} onClick={enviarAlAsistente} disabled={!actual.texto}>
                ENVIAR AL ASISTENTE
              </button>
            </div>
          )}
        </section>

        <section className={ESTILOS.historial} aria-label="Historial de transcripciones">
          <h3 className={ESTILOS.subtitulo}>HISTORIAL</h3>
          {historial.length === 0 && <p className={ESTILOS.tenue}>Aún no hay transcripciones.</p>}
          <ol className={ESTILOS.lista}>
            {historial.map((fila, posicion) => (
              <li key={`${historial.length - posicion}`} className={ESTILOS.fila}>
                <span className={ESTILOS.filaTexto} title={fila.texto}>{fila.texto || '(vacío)'}</span>
                <span className={ESTILOS.filaMeta}>
                  {fila.intencion.resumen} · {fila.proveedor} · {formatoMs(fila.latenciaServidorMs)}
                </span>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </Panel>
  )
}

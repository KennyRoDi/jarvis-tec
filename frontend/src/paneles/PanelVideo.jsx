// Modo «video» (Etapa 2, V-07), con dos pestañas:
// - ARCHIVO: un video cargado o grabado con la cámara (MediaRecorder) va a `POST /api/vision/video`; luego se reproduce
//   con la etiqueta del cuadro procesado más reciente según su `t_seg`, el resumen y los FPS de inferencia.
// - EN VIVO: la cámara se clasifica cuadro a cuadro con `/clasificar` (una solicitud a la vez) y se mide el FPS real.

import { useEffect, useRef, useState } from 'react'
import { clasificarImagen, clasificarVideo } from '../api/cliente'
import { Panel } from '../componentes/comunes/Panel'
import { obtenerStream } from '../flujos/medios'
import { porcentaje } from '../utilidades/formato'
import { MensajeError, RecuadroRostro, SelectorModelo } from './PanelImagenVideo.comun'
import {
  capturarCuadro, etiquetaClase, mensajeError, useCamaraCompartida, useCancelable, useModelosVision,
} from './PanelImagenVideo.hooks'
import {
  crearMedidorFps, crearReintentos, cuadroEnTiempo, esCancelacion, filasResumen, FPS_MINIMO, LIMITE_GRABACION_MS,
  tipoGrabacion, validarArchivo,
} from './PanelVideo.logica'
import ESTILOS from './PanelImagenVideo.module.css'

const PESTANAS = [{ id: 'archivo', etiqueta: 'ARCHIVO' }, { id: 'vivo', etiqueta: 'EN VIVO' }]

export function PanelVideo() {
  const modelos = useModelosVision()
  const [pestana, setPestana] = useState('archivo')
  return (
    <Panel titulo="VIDEO" meta={modelos.catalogo ? `PROVEEDOR ${modelos.catalogo.proveedor.toUpperCase()}` : 'V-07'}
      className={ESTILOS.panel}>
      <div className={ESTILOS.cuerpo} style={{ gridTemplateRows: 'auto minmax(0, 1fr)' }}>
        <div className={ESTILOS.controles} style={{ gridColumn: '1 / -1' }}>
          {PESTANAS.map(({ id, etiqueta }) => (
            <button key={id} type="button" className={ESTILOS.boton} data-activo={pestana === id} onClick={() => setPestana(id)}>
              {etiqueta}
            </button>
          ))}
          <SelectorModelo disponibles={modelos.disponibles} modelo={modelos.modelo} alCambiar={modelos.setModelo} />
          <MensajeError texto={modelos.error ?? modelos.aviso} />
        </div>
        {pestana === 'archivo' ? <VideoArchivo modelo={modelos.modelo} /> : <VideoEnVivo modelo={modelos.modelo} />}
      </div>
    </Panel>
  )
}

// ---------------------------------------------------------------- archivo o grabación

function VideoArchivo({ modelo }) {
  const [video, setVideo] = useState(null) // { blob, url, nombre }
  const [cadaN, setCadaN] = useState(1)
  const [resultado, setResultado] = useState(null)
  const [cargando, setCargando] = useState(false)
  const [error, setError] = useState(null)
  const [grabando, setGrabando] = useState(false)
  const entrada = useRef(null)
  const peticion = useCancelable()

  useEffect(() => () => video && URL.revokeObjectURL(video.url), [video])

  const usar = (blob, nombre) => {
    const problema = validarArchivo(blob, 'video')
    peticion.cancelar() // el análisis en curso era del video anterior: no sigue subiendo ni pisa el resultado
    setCargando(false)
    setResultado(null)
    setError(problema)
    if (!problema) setVideo({ blob, url: URL.createObjectURL(blob), nombre })
  }

  const analizar = async () => {
    const signal = peticion.iniciar()
    setCargando(true)
    setError(null)
    try {
      const respuesta = await clasificarVideo(video.blob, { modelo, cadaN, signal })
      if (!signal.aborted) setResultado(respuesta)
    } catch (motivo) {
      if (!esCancelacion(motivo) && !signal.aborted) setError(mensajeError(motivo))
    } finally {
      if (!signal.aborted) setCargando(false)
    }
  }

  return (
    <>
      <div className={ESTILOS.columna}>
        <div className={ESTILOS.controles}>
          <button type="button" className={ESTILOS.boton} disabled={grabando} onClick={() => entrada.current?.click()}>CARGAR</button>
          <input ref={entrada} type="file" accept="video/mp4,video/webm" className={ESTILOS.archivoOculto}
            onChange={(evento) => evento.target.files?.[0] && usar(evento.target.files[0], evento.target.files[0].name)} />
          <Grabadora grabando={grabando} setGrabando={setGrabando} alTerminar={(blob) => usar(blob, 'grabacion.webm')}
            alFallar={setError} />
          {video && !grabando && (
            <a className={ESTILOS.boton} href={video.url} download={video.nombre}>GUARDAR</a>
          )}
        </div>
        {!grabando && (video
          ? <Reproductor url={video.url} resultado={resultado} />
          : <div className={ESTILOS.lienzo}><p className={ESTILOS.vacio}>CARGUE UN VIDEO MP4 O WEBM, O GRÁBELO CON LA CÁMARA</p></div>)}
      </div>

      <div className={ESTILOS.columna}>
        <div className={ESTILOS.controles}>
          <label className={ESTILOS.etiquetaCampo}>
            UNO DE CADA
            <input type="number" min="1" step="1" className={ESTILOS.numero} value={cadaN}
              onChange={(evento) => setCadaN(Math.max(1, Math.floor(Number(evento.target.value) || 1)))} />
            CUADROS
          </label>
          <button type="button" className={ESTILOS.boton} disabled={!video || cargando || grabando || !modelo} onClick={analizar}>
            {cargando ? 'ANALIZANDO…' : 'ANALIZAR'}
          </button>
        </div>
        <MensajeError texto={error} />
        {resultado && <ResumenVideo resultado={resultado} />}
      </div>
    </>
  )
}

/** Graba la cámara de la sesión con MediaRecorder (webm) hasta que se detiene. */
function Grabadora({ grabando, setGrabando, alTerminar, alFallar }) {
  const vista = useRef(null)
  const grabadora = useRef(null)
  const limite = useRef(null)
  useCamaraCompartida(vista, grabando)

  const empezar = async () => {
    try {
      const tipo = tipoGrabacion((candidato) => window.MediaRecorder?.isTypeSupported?.(candidato))
      if (!tipo) throw new Error('El navegador no puede grabar video.')
      const stream = await obtenerStream('video')
      const partes = []
      const nueva = new MediaRecorder(stream, { mimeType: tipo })
      nueva.ondataavailable = (evento) => evento.data.size && partes.push(evento.data)
      nueva.onstop = () => {
        clearTimeout(limite.current)
        alTerminar(new Blob(partes, { type: tipo.split(';')[0] }))
      }
      nueva.start(250)
      grabadora.current = nueva
      limite.current = setTimeout(detener, LIMITE_GRABACION_MS) // sin tope, el webm podría pasar de 100 MB (M15)
      setGrabando(true)
    } catch (motivo) {
      alFallar(mensajeError(motivo))
    }
  }

  const detener = () => {
    clearTimeout(limite.current)
    if (grabadora.current?.state === 'recording') grabadora.current.stop()
    grabadora.current = null
    setGrabando(false)
  }

  // Al desmontar (p. ej. cambiar de pestaña) la grabación se descarta: sin anular `onstop` crearía una URL que nadie
  // revoca y actualizaría un panel que ya no existe (M15).
  useEffect(() => () => {
    clearTimeout(limite.current)
    const actual = grabadora.current
    if (actual?.state === 'recording') {
      actual.onstop = null
      actual.stop()
    }
  }, [])

  return (
    <>
      <button type="button" className={ESTILOS.boton} data-activo={grabando} onClick={grabando ? detener : empezar}>
        {grabando ? 'DETENER' : 'GRABAR'}
      </button>
      {grabando && (
        <div className={ESTILOS.lienzo} style={{ flexBasis: '100%' }}>
          <div className={ESTILOS.medio}>
            <video ref={vista} muted playsInline />
            <span className={ESTILOS.insignia} data-alerta="true">● GRABANDO</span>
          </div>
        </div>
      )}
    </>
  )
}

/** El video con la etiqueta del cuadro procesado más reciente según el tiempo de reproducción. */
function Reproductor({ url, resultado }) {
  const video = useRef(null)
  const [cuadro, setCuadro] = useState(null)
  const [tamano, setTamano] = useState({ ancho: 0, alto: 0 })

  // La etiqueta sigue al tiempo de reproducción: con los eventos del video (saltos, pausa) y, mientras se reproduce,
  // en cada cuadro de animación (timeupdate solo llega ~4 veces por segundo).
  useEffect(() => {
    const elemento = video.current
    if (!resultado || !elemento) return undefined
    let marco = null
    const actualizar = () => {
      const actual = cuadroEnTiempo(resultado.cuadros, elemento.currentTime)
      setCuadro((anterior) => (anterior === actual ? anterior : actual))
    }
    const animar = () => {
      actualizar()
      marco = elemento.paused ? null : requestAnimationFrame(animar)
    }
    const alReproducir = () => {
      if (marco == null) animar()
    }
    const eventos = { seeked: actualizar, timeupdate: actualizar, loadeddata: actualizar, play: alReproducir }
    Object.entries(eventos).forEach(([nombre, manejador]) => elemento.addEventListener(nombre, manejador))
    actualizar()
    return () => {
      Object.entries(eventos).forEach(([nombre, manejador]) => elemento.removeEventListener(nombre, manejador))
      if (marco != null) cancelAnimationFrame(marco)
    }
  }, [resultado])

  return (
    <div className={ESTILOS.lienzo}>
      <div className={ESTILOS.medio}>
        <video ref={video} src={url} controls playsInline
          onLoadedMetadata={(evento) => setTamano({ ancho: evento.target.videoWidth, alto: evento.target.videoHeight })} />
        {resultado && cuadro && (
          <>
            <RecuadroRostro rostro={cuadro.rostro} ancho={tamano.ancho} alto={tamano.alto}
              etiqueta={etiquetaClase(cuadro.clase, cuadro.confianza)} />
            <span className={ESTILOS.insignia}>
              #{cuadro.indice} · {cuadro.clase ? etiquetaClase(cuadro.clase, cuadro.confianza) : 'SIN ROSTRO'}
            </span>
          </>
        )}
      </div>
    </div>
  )
}

function ResumenVideo({ resultado }) {
  const lento = resultado.fps_inferencia < FPS_MINIMO
  return (
    <section className={ESTILOS.columna}>
      <dl className={ESTILOS.datos}>
        <dt>FPS INFERENCIA</dt>
        <dd style={lento ? { color: 'var(--color-ambar)' } : undefined}>
          {resultado.fps_inferencia} {lento ? `(meta ≥ ${FPS_MINIMO})` : ''}
        </dd>
        <dt>LATENCIA MEDIA</dt>
        <dd>{resultado.latencia_ms_media} ms por cuadro</dd>
        <dt>CUADROS</dt>
        <dd>{resultado.frames_procesados} de {resultado.frames_total} · {resultado.fps_origen} FPS de origen</dd>
        <dt>PROVEEDOR</dt>
        <dd>{resultado.proveedor}</dd>
        <dt>MODELO</dt>
        <dd>{resultado.modelo}</dd>
      </dl>
      <h3 className={ESTILOS.subtitulo}>RESUMEN</h3>
      <dl className={ESTILOS.puntajes}>
        {filasResumen(resultado.resumen).map(({ clase, cantidad, fraccion }, posicion) => (
          <div key={clase} className={ESTILOS.puntaje} data-dominante={posicion === 0 && clase !== 'sin_rostro'}>
            <div className={ESTILOS.filaPuntaje}>
              <dt>{clase === 'sin_rostro' ? 'SIN ROSTRO' : clase.toUpperCase()}</dt>
              <dd>{cantidad} · {porcentaje(fraccion)} %</dd>
            </div>
            <div className={ESTILOS.pista}>
              <div className={ESTILOS.barra} style={{ width: `${fraccion * 100}%` }} />
            </div>
          </div>
        ))}
      </dl>
    </section>
  )
}

// ---------------------------------------------------------------- cámara en vivo

function VideoEnVivo({ modelo }) {
  const video = useRef(null)
  const [activo, setActivo] = useState(false)
  const [resultado, setResultado] = useState(null)
  const [fps, setFps] = useState(null)
  const [error, setError] = useState(null)
  const [tamano, setTamano] = useState({ ancho: 0, alto: 0 })
  const errorCamara = useCamaraCompartida(video, true)

  useEffect(() => {
    if (!activo || !modelo) return undefined
    let vigente = true
    // Al cambiar de modelo o detener, la solicitud en vuelo se cancela: nunca hay dos a la vez (M15).
    const control = new AbortController()
    const medidor = crearMedidorFps()
    const reintentos = crearReintentos()
    const lienzo = document.createElement('canvas')
    const esperar = (ms) => new Promise((resolver) => setTimeout(resolver, ms))
    const ciclo = async () => {
      while (vigente) {
        const blob = await capturarCuadro(video.current, lienzo)
        if (!blob) {
          await esperar(100)
          continue
        }
        try {
          const respuesta = await clasificarImagen(blob, { modelo, signal: control.signal })
          if (!vigente) return
          reintentos.exito()
          medidor.registrar(performance.now())
          setResultado(respuesta)
          setFps(medidor.fps())
          setError(null)
        } catch (motivo) {
          if (!vigente || esCancelacion(motivo)) return
          setError(mensajeError(motivo))
          if (reintentos.fallo()) {
            setActivo(false)
            return
          }
          await esperar(500) // un error suelto (p. ej. tiempo agotado) no detiene la cámara
        }
      }
    }
    ciclo()
    return () => {
      vigente = false
      control.abort()
    }
  }, [activo, modelo])

  const lento = fps != null && fps < FPS_MINIMO
  return (
    <>
      <div className={ESTILOS.columna}>
        <div className={ESTILOS.controles}>
          <button type="button" className={ESTILOS.boton} data-activo={activo} disabled={!modelo}
            onClick={() => { setActivo(!activo); setFps(null) }}>
            {activo ? 'DETENER' : 'INICIAR'}
          </button>
        </div>
        <div className={ESTILOS.lienzo}>
          <div className={ESTILOS.medio}>
            <video ref={video} muted playsInline
              onLoadedMetadata={(evento) => setTamano({ ancho: evento.target.videoWidth, alto: evento.target.videoHeight })} />
            {activo && resultado && (
              <>
                <RecuadroRostro rostro={resultado.rostro} ancho={tamano.ancho} alto={tamano.alto}
                  etiqueta={etiquetaClase(resultado.clase, resultado.confianza)} />
                <span className={ESTILOS.insignia} data-alerta={lento}>
                  {fps == null ? '— FPS' : `${fps.toFixed(1)} FPS`}
                </span>
              </>
            )}
          </div>
        </div>
        <MensajeError texto={errorCamara} />
      </div>

      <div className={ESTILOS.columna}>
        <MensajeError texto={error} />
        <dl className={ESTILOS.datos}>
          <dt>FPS</dt>
          <dd style={lento ? { color: 'var(--color-ambar)' } : undefined}>
            {fps == null ? '—' : fps.toFixed(1)} {lento ? `(meta ≥ ${FPS_MINIMO})` : ''}
          </dd>
          <dt>CLASE</dt>
          <dd>{resultado ? (resultado.clase ? etiquetaClase(resultado.clase, resultado.confianza) : 'SIN ROSTRO') : '—'}</dd>
          <dt>LATENCIA</dt>
          <dd>{resultado ? `${resultado.latencia_ms} ms` : '—'}</dd>
          <dt>PROVEEDOR</dt>
          <dd>{resultado?.proveedor ?? '—'}</dd>
        </dl>
        <p className={ESTILOS.tenue}>
          Una solicitud a la vez: el FPS incluye la captura, el envío y la respuesta, como en la demostración.
        </p>
      </div>
    </>
  )
}

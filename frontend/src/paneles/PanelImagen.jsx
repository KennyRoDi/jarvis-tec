// Modo «imagen» (Etapa 2, V-07): una imagen cargada, arrastrada o capturada de la cámara se clasifica con un modelo
// propio (`POST /api/vision/clasificar`), o con todos los disponibles para compararlos sobre la misma imagen.

import { useEffect, useRef, useState } from 'react'
import { clasificarImagen } from '../api/cliente'
import { Panel } from '../componentes/comunes/Panel'
import { MensajeError, RecuadroRostro, ResultadoClasificacion, SelectorModelo } from './PanelImagenVideo.comun'
import {
  capturarCuadro, etiquetaClase, mensajeError, useCamaraCompartida, useCancelable, useModelosVision,
} from './PanelImagenVideo.hooks'
import { esCancelacion, tituloComparacion, validarArchivo } from './PanelVideo.logica'
import ESTILOS from './PanelImagenVideo.module.css'

export function PanelImagen() {
  const { disponibles, error: errorCatalogo, aviso, modelo, setModelo, catalogo } = useModelosVision()
  const [imagen, setImagen] = useState(null) // { blob, url, ancho, alto }
  const [recortar, setRecortar] = useState(true)
  const [resultados, setResultados] = useState([])
  const [cargando, setCargando] = useState(false)
  const [error, setError] = useState(null)
  const [camara, setCamara] = useState(false)
  const [arrastrando, setArrastrando] = useState(false)
  const entrada = useRef(null)
  const video = useRef(null)
  const errorCamara = useCamaraCompartida(video, camara)
  const peticion = useCancelable()

  useEffect(() => () => imagen && URL.revokeObjectURL(imagen.url), [imagen])

  const usar = (blob) => {
    const problema = validarArchivo(blob, 'imagen')
    peticion.cancelar() // una clasificación en curso era de la imagen anterior
    setCargando(false)
    setResultados([])
    setError(problema)
    if (problema) return
    const url = URL.createObjectURL(blob)
    const elemento = new Image()
    elemento.onload = () => setImagen({ blob, url, ancho: elemento.naturalWidth, alto: elemento.naturalHeight })
    elemento.onerror = () => {
      URL.revokeObjectURL(url) // nunca llega a `imagen`, así que el efecto de limpieza no la revocaría (M15)
      setError('No se pudo leer la imagen.')
    }
    elemento.src = url
  }

  const capturar = async () => {
    const blob = await capturarCuadro(video.current)
    if (blob) {
      setCamara(false)
      usar(blob)
    }
  }

  const clasificar = async (modelos) => {
    if (!imagen) return
    const signal = peticion.iniciar()
    setCargando(true)
    setError(null)
    try {
      const respuestas = await Promise.all(modelos.map((nombre) =>
        clasificarImagen(imagen.blob, { modelo: nombre, recortarRostro: recortar, signal })))
      if (!signal.aborted) setResultados(respuestas)
    } catch (motivo) {
      if (esCancelacion(motivo) || signal.aborted) return
      setResultados([])
      setError(mensajeError(motivo))
    } finally {
      if (!signal.aborted) setCargando(false)
    }
  }

  const principal = resultados[0]
  const listo = Boolean(imagen) && !cargando && disponibles.length > 0

  return (
    <Panel titulo="IMAGEN" meta={catalogo ? `PROVEEDOR ${catalogo.proveedor.toUpperCase()}` : 'V-07'} className={ESTILOS.panel}>
      <div className={ESTILOS.cuerpo}>
        <div className={ESTILOS.columna}>
          <div className={ESTILOS.controles}>
            <button type="button" className={ESTILOS.boton} onClick={() => entrada.current?.click()}>CARGAR</button>
            <button type="button" className={ESTILOS.boton} data-activo={camara} onClick={() => setCamara(!camara)}>CÁMARA</button>
            {camara && <button type="button" className={ESTILOS.boton} onClick={capturar}>CAPTURAR</button>}
            <input ref={entrada} type="file" accept="image/jpeg,image/png" className={ESTILOS.archivoOculto}
              onChange={(evento) => evento.target.files?.[0] && usar(evento.target.files[0])} />
          </div>
          <div className={ESTILOS.lienzo} data-arrastrando={arrastrando}
            onDragOver={(evento) => { evento.preventDefault(); setArrastrando(true) }}
            onDragLeave={() => setArrastrando(false)}
            onDrop={(evento) => {
              evento.preventDefault()
              setArrastrando(false)
              const archivo = evento.dataTransfer.files?.[0]
              if (archivo) usar(archivo)
            }}>
            {camara ? (
              <div className={ESTILOS.medio}><video ref={video} muted playsInline /></div>
            ) : imagen ? (
              <div className={ESTILOS.medio}>
                <img src={imagen.url} alt="Imagen a clasificar" />
                {principal && (
                  <RecuadroRostro rostro={principal.rostro} ancho={imagen.ancho} alto={imagen.alto}
                    etiqueta={etiquetaClase(principal.clase, principal.confianza)} />
                )}
              </div>
            ) : (
              <p className={ESTILOS.vacio}>ARRASTRE UNA IMAGEN JPEG O PNG, CÁRGUELA O CAPTÚRELA CON LA CÁMARA</p>
            )}
          </div>
          <MensajeError texto={errorCamara && camara ? errorCamara : null} />
        </div>

        <div className={ESTILOS.columna}>
          <div className={ESTILOS.controles}>
            <SelectorModelo disponibles={disponibles} modelo={modelo} alCambiar={setModelo} deshabilitado={cargando} />
            <label className={ESTILOS.etiquetaCampo}>
              <input type="checkbox" checked={recortar} onChange={(evento) => setRecortar(evento.target.checked)} />
              RECORTAR ROSTRO
            </label>
          </div>
          <div className={ESTILOS.controles}>
            <button type="button" className={ESTILOS.boton} disabled={!listo} onClick={() => clasificar([modelo])}>
              {cargando ? 'CLASIFICANDO…' : 'CLASIFICAR'}
            </button>
            <button type="button" className={ESTILOS.boton} disabled={!listo || disponibles.length < 2}
              onClick={() => clasificar(disponibles.map((info) => info.nombre))}>
              COMPARAR MODELOS
            </button>
          </div>
          <MensajeError texto={errorCatalogo ?? aviso ?? error} />
          {resultados.length > 1 ? (
            <div className={ESTILOS.comparacion}>
              {resultados.map((resultado) => (
                <ResultadoClasificacion key={resultado.modelo} resultado={resultado}
                  titulo={tituloComparacion(disponibles, resultado.modelo)} />
              ))}
            </div>
          ) : (
            <ResultadoClasificacion resultado={principal} />
          )}
        </div>
      </div>
    </Panel>
  )
}

// Componentes compartidos por PanelImagen y PanelVideo (V-07): selector de modelo, recuadro del rostro y resultado de
// `/clasificar`. Los hooks están en PanelImagenVideo.hooks.js y la lógica pura en PanelVideo.logica.js.

import { porcentaje } from '../utilidades/formato'
import { advertenciaDe, filasPuntajes, recuadroRelativo } from './PanelVideo.logica'
import ESTILOS from './PanelImagenVideo.module.css'

export function SelectorModelo({ disponibles, modelo, alCambiar, deshabilitado = false }) {
  const advertencia = advertenciaDe(disponibles, modelo)
  return (
    <>
      <label className={ESTILOS.etiquetaCampo}>
        MODELO
        <select className={ESTILOS.selector} value={modelo ?? ''} disabled={deshabilitado || !disponibles.length}
          onChange={(evento) => alCambiar(evento.target.value)}>
          {!disponibles.length && <option value="">sin modelos</option>}
          {disponibles.map((info) => (
            <option key={info.nombre} value={info.nombre}>
              {info.arquitectura ?? info.nombre} · F1 {info.metricas?.f1_macro?.toFixed(2) ?? '—'}
              {info.advertencia ? ' · DESARROLLO' : ''}
            </option>
          ))}
        </select>
      </label>
      {advertencia && <p className={ESTILOS.error} role="note">MODELO DE DESARROLLO: {advertencia}</p>}
    </>
  )
}

/** Recuadro del rostro sobre la imagen o el video, con la clase encima. */
export function RecuadroRostro({ rostro, ancho, alto, etiqueta }) {
  const estilo = recuadroRelativo(rostro, ancho, alto)
  if (!estilo) return null
  return (
    <div className={ESTILOS.recuadro} style={estilo}>
      {etiqueta && <span className={ESTILOS.etiquetaRecuadro}>{etiqueta}</span>}
    </div>
  )
}

/** Resultado de `/clasificar`: clase, confianza, latencia, proveedor y puntajes. */
export function ResultadoClasificacion({ resultado, titulo }) {
  if (!resultado) return null
  const sinRostro = resultado.clase == null
  return (
    <section className={ESTILOS.columna}>
      {titulo && <h3 className={ESTILOS.subtitulo}>{titulo}</h3>}
      <div className={ESTILOS.clase}>{sinRostro ? 'SIN ROSTRO' : resultado.clase.toUpperCase()}</div>
      <dl className={ESTILOS.datos}>
        <dt>CONFIANZA</dt>
        <dd>{sinRostro ? '—' : `${porcentaje(resultado.confianza)} %`}</dd>
        <dt>LATENCIA</dt>
        <dd>{resultado.latencia_ms} ms</dd>
        <dt>PROVEEDOR</dt>
        <dd>{resultado.proveedor}</dd>
        <dt>MODELO</dt>
        <dd>{resultado.modelo}</dd>
      </dl>
      {!sinRostro && <Puntajes puntajes={resultado.puntajes} />}
    </section>
  )
}

export function Puntajes({ puntajes }) {
  return (
    <dl className={ESTILOS.puntajes}>
      {filasPuntajes(puntajes).map(({ clase, valor, dominante }) => (
        <div key={clase} className={ESTILOS.puntaje} data-dominante={dominante}>
          <div className={ESTILOS.filaPuntaje}>
            <dt>{clase.toUpperCase()}</dt>
            <dd>{valor.toFixed(2)}</dd>
          </div>
          <div className={ESTILOS.pista}>
            <div className={ESTILOS.barra} style={{ width: `${valor * 100}%` }} />
          </div>
        </div>
      ))}
    </dl>
  )
}

export function MensajeError({ texto }) {
  return texto ? <p className={ESTILOS.error} role="alert">{texto}</p> : null
}

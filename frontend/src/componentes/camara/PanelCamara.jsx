// Panel de cámara (SPEC §8, flujo 1, y §6): video espejado, recuadro del rostro principal, puntajes de emoción y
// cuenta regresiva del análisis. El stream lo maneja useCamara y el análisis periódico useEmocion.

import { useEffect, useRef, useState } from 'react'
import { INTERVALO_EMOCION_MS } from '../../configuracion'
import { useStore } from '../../estado/store'
import { ESTADOS_ANALISIS } from '../../flujos/emocion'
import { PERMISOS } from '../../flujos/medios'
import { useCamara } from '../../hooks/useCamara'
import { useEmocion } from '../../hooks/useEmocion'
import { useReloj } from '../../hooks/useReloj'
import { recuadroEnPantalla } from '../../utilidades/camara'
import { porcentaje } from '../../utilidades/formato'
import { Panel } from '../comunes/Panel'
import { PuntajesEmocion } from './PuntajesEmocion'
import ESTILOS from './PanelCamara.module.css'

const SEGMENTOS = 5
const ANCHO_ETIQUETA = 110 // px aproximados de «SORPRESA 100 %»
const SEGUNDOS_POR_SEGMENTO = INTERVALO_EMOCION_MS / 1000 / SEGMENTOS

const AVISO_PERMISO = {
  [PERMISOS.DENEGADO]: { titulo: 'PERMISO DE CÁMARA DENEGADO', texto: 'Habilita la cámara en la configuración del sistema para analizar emociones.' },
  [PERMISOS.NO_ENCONTRADO]: { titulo: 'CÁMARA NO ENCONTRADA', texto: 'Conecta una cámara o cierra la aplicación que la está usando.' },
  [PERMISOS.NO_DISPONIBLE]: { titulo: 'CÁMARA NO DISPONIBLE', texto: 'Este navegador no da acceso a la cámara.' },
}

/** Tamaño en pantalla de un elemento, actualizado con ResizeObserver. */
function useTamano(ref) {
  const [tamano, setTamano] = useState({ ancho: 0, alto: 0 })
  useEffect(() => {
    const observador = new ResizeObserver(([{ contentRect }]) => setTamano({ ancho: contentRect.width, alto: contentRect.height }))
    observador.observe(ref.current)
    return () => observador.disconnect()
  }, [ref])
  return tamano
}

function Recuadro({ rostro, imagen, mostrado }) {
  if (!imagen.ancho || !mostrado.ancho) return null
  const caja = recuadroEnPantalla(rostro.rectangulo, imagen, mostrado)
  const valor = rostro.puntajes?.[rostro.emocion_dominante]
  // La etiqueta va a la derecha del recuadro (como el diseño) salvo que no quepa dentro del video.
  const lado = caja.x + caja.ancho + ANCHO_ETIQUETA > mostrado.ancho ? 'izquierda' : 'derecha'
  return (
    <div className={ESTILOS.recuadro} style={{ left: caja.x, top: caja.y, width: caja.ancho, height: caja.alto }}>
      <span className={ESTILOS.esquina} data-pos="si" />
      <span className={ESTILOS.esquina} data-pos="sd" />
      <span className={ESTILOS.esquina} data-pos="ii" />
      <span className={ESTILOS.esquina} data-pos="id" />
      <span className={ESTILOS.etiqueta} data-lado={lado}>
        {rostro.emocion_dominante.toUpperCase()}
        {valor != null && ` ${porcentaje(valor)} %`}
      </span>
    </div>
  )
}

function CuentaAnalisis({ permiso }) {
  const analisis = useStore((estado) => estado.analisis)
  const ahora = useReloj(500)
  const restante = analisis.proximo ? Math.max(0, Math.ceil((analisis.proximo - ahora.getTime()) / 1000)) : null

  let rotulo = 'PRÓXIMO ANÁLISIS EN'
  let valor = restante == null ? '—' : `${restante} S`
  let tono = 'normal'
  if (analisis.estado === ESTADOS_ANALISIS.DESARROLLO) [rotulo, valor, tono] = ['ANÁLISIS', 'EN DESARROLLO', 'ambar']
  else if (analisis.estado === ESTADOS_ANALISIS.CUOTA) [rotulo, valor, tono] = ['ANÁLISIS', 'LÍMITE DIARIO ALCANZADO', 'ambar']
  else if (permiso !== PERMISOS.CONCEDIDO && permiso !== 'pendiente') [rotulo, valor, tono] = ['ANÁLISIS', 'EN PAUSA', 'ambar']

  return (
    <div className={ESTILOS.cuenta}>
      <span>
        {rotulo} <span className={ESTILOS.cuentaValor} data-tono={tono}>{valor}</span>
      </span>
      <div className={ESTILOS.segmentos} aria-hidden="true">
        {Array.from({ length: SEGMENTOS }, (_, segmento) => (
          <span
            key={segmento}
            className={ESTILOS.segmento}
            data-activo={restante != null && restante <= (SEGMENTOS - segmento) * SEGUNDOS_POR_SEGMENTO}
          />
        ))}
      </div>
    </div>
  )
}

export function PanelCamara() {
  const video = useRef(null)
  const caja = useRef(null)
  const { reintentar } = useCamara(video)
  useEmocion(video)
  const mostrado = useTamano(caja)

  const camara = useStore((estado) => estado.camara)
  const emocion = useStore((estado) => estado.emocion)
  const enVivo = camara.permiso === PERMISOS.CONCEDIDO && camara.ancho != null
  const aviso = AVISO_PERMISO[camara.permiso]
  const sinRostro = enVivo && emocion?.cantidad === 0
  const principal = enVivo ? emocion?.principal : null
  const meta = camara.fps ? `CAM-01 · ${Math.round(camara.fps)} FPS` : 'CAM-01'
  const pie = !enVivo || !emocion ? null : sinRostro ? 'ROSTROS 0 · BUSCANDO…' : `ROSTROS ${String(emocion.cantidad).padStart(2, '0')}`

  return (
    <Panel corte="a" titulo="CÁMARA" meta={meta} interiorClassName={ESTILOS.interior} data-despliegue="5">
      <div ref={caja} className={ESTILOS.video}>
        <video ref={video} className={ESTILOS.imagen} data-visible={enVivo} muted playsInline aria-label="Video de la cámara" />
        {!enVivo && !aviso && <div className={ESTILOS.inactiva}>CÁMARA INACTIVA</div>}
        {aviso && (
          <div className={ESTILOS.denegada} role="alert">
            <span className={ESTILOS.rombo} aria-hidden="true">
              <span>!</span>
            </span>
            <span className={ESTILOS.denegadaTitulo}>{aviso.titulo}</span>
            <span className={ESTILOS.denegadaTexto}>{aviso.texto}</span>
            <button type="button" className={ESTILOS.reintentar} onClick={reintentar}>
              REINTENTAR
            </button>
          </div>
        )}
        {principal && (
          <Recuadro rostro={principal} imagen={{ ancho: camara.ancho, alto: camara.alto }} mostrado={mostrado} />
        )}
        {sinRostro && (
          <div className={ESTILOS.sinRostro}>
            <span className={ESTILOS.marcoVacio} />
            <span className={ESTILOS.sinRostroTexto}>SIN ROSTRO DETECTADO</span>
          </div>
        )}
        {enVivo && (
          <span className={ESTILOS.enVivo}>
            <span className={ESTILOS.puntoVivo} aria-hidden="true" />
            EN VIVO
          </span>
        )}
        {enVivo && (
          <span className={ESTILOS.resolucion}>
            {camara.ancho}×{camara.alto}
          </span>
        )}
        {pie && <span className={ESTILOS.pie}>{pie}</span>}
      </div>
      <PuntajesEmocion puntajes={principal?.puntajes ?? null} />
      <CuentaAnalisis permiso={camara.permiso} />
    </Panel>
  )
}

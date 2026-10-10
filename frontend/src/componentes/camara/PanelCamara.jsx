// Panel de cámara: video, recuadro del rostro, puntajes de emoción y cuenta regresiva del análisis.
// El stream y el análisis periódico se conectan en la fase de flujos (useCamara / useEmocion).

import { INTERVALO_EMOCION_MS } from '../../configuracion'
import { useStore } from '../../estado/store'
import { Panel } from '../comunes/Panel'
import { PuntajesEmocion } from './PuntajesEmocion'
import estilos from './PanelCamara.module.css'

const SEGMENTOS = Math.round(INTERVALO_EMOCION_MS / 1000)

export function PanelCamara() {
  const camara = useStore((s) => s.camara)
  const emocion = useStore((s) => s.emocion)
  const rostro = emocion?.rostros?.[0] ?? null
  const enVivo = camara.permiso === 'concedido' && camara.ancho != null
  const meta = camara.fps ? `CAM-01 · ${Math.round(camara.fps)} FPS` : 'CAM-01'

  return (
    <Panel corte="a" titulo="CÁMARA" meta={meta} interiorClassName={estilos.interior} data-despliegue="5">
      <div className={estilos.video}>
        {!enVivo && <div className={estilos.inactiva}>CÁMARA INACTIVA</div>}
        {enVivo && (
          <span className={estilos.enVivo}>
            <span className={estilos.puntoVivo} aria-hidden="true" />
            EN VIVO
          </span>
        )}
        {camara.ancho && (
          <span className={estilos.resolucion}>
            {camara.ancho}×{camara.alto}
          </span>
        )}
        {emocion && <span className={estilos.pie}>ROSTROS {String(emocion.cantidad).padStart(2, '0')}</span>}
      </div>
      <PuntajesEmocion puntajes={rostro?.puntajes ?? null} />
      <div className={estilos.cuenta}>
        <span>
          PRÓXIMO ANÁLISIS EN <span className={estilos.cuentaValor}>—</span>
        </span>
        <div className={estilos.segmentos}>
          {Array.from({ length: SEGMENTOS }, (_, i) => (
            <span key={i} className={estilos.segmento} />
          ))}
        </div>
      </div>
    </Panel>
  )
}

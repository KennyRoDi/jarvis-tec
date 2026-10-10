// Panel de respuesta: texto de la última predicción y el historial de la sesión.

import { useStore } from '../../estado/store'
import { Panel } from '../comunes/Panel'
import { Historial } from './Historial'
import estilos from './PanelRespuesta.module.css'

export function PanelRespuesta() {
  const respuesta = useStore((s) => s.respuesta)
  const meta = respuesta ? `${respuesta.modelo.toUpperCase()} · ${respuesta.hora}` : null

  return (
    <Panel corte="a" titulo="RESPUESTA" meta={meta} interiorClassName={estilos.interior}>
      <p className={estilos.texto} data-aviso={respuesta?.aviso ?? false} data-vacio={!respuesta}>
        {respuesta ? respuesta.texto : 'Sin respuestas todavía.'}
      </p>
      <Historial />
    </Panel>
  )
}

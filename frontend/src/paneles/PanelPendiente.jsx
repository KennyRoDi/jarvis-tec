// Panel provisional de un modo aún sin implementar: dice qué tarea del backlog lo completa.

import { Panel } from '../componentes/comunes/Panel'
import ESTILOS from './Paneles.module.css'

export function PanelPendiente({ modo }) {
  return (
    <Panel titulo={modo.etiqueta} meta={modo.tarea} className={ESTILOS.panel}>
      <div className={ESTILOS.pendiente}>
        <p>{modo.descripcion}.</p>
        <p className={ESTILOS.tenue}>Pendiente: tarea {modo.tarea} de specs/etapa2/backlog.md.</p>
      </div>
    </Panel>
  )
}

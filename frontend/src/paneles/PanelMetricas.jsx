// Modo «metricas» (Etapa 2). Responsable: Dev 2 (A-07). Mientras tanto muestra el panel provisional.

import { MODOS } from './modos'
import { PanelPendiente } from './PanelPendiente'

const MODO = MODOS.find((modo) => modo.id === 'metricas')

export function PanelMetricas() {
  return <PanelPendiente modo={MODO} />
}

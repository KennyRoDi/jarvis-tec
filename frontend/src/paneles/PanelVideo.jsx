// Modo «video» (Etapa 2). Responsable: Dev 1 (V-07). Mientras tanto muestra el panel provisional.

import { MODOS } from './modos'
import { PanelPendiente } from './PanelPendiente'

const MODO = MODOS.find((modo) => modo.id === 'video')

export function PanelVideo() {
  return <PanelPendiente modo={MODO} />
}

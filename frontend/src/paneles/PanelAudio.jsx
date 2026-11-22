// Modo «audio» (Etapa 2). Responsable: Dev 2 (A-06). Mientras tanto muestra el panel provisional.

import { MODOS } from './modos'
import { PanelPendiente } from './PanelPendiente'

const MODO = MODOS.find((modo) => modo.id === 'audio')

export function PanelAudio() {
  return <PanelPendiente modo={MODO} />
}

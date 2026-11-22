// Panel de cada modo nuevo (Etapa 2). El modo «asistente» lo dibuja App.jsx con el HUD de la Etapa 1.
// Una línea por modo: cada desarrollador solo toca la de su panel (specs/etapa2/backlog.md).

import { PanelAudio } from './PanelAudio'
import { PanelImagen } from './PanelImagen'
import { PanelMetricas } from './PanelMetricas'
import { PanelVideo } from './PanelVideo'

export const PANELES = Object.freeze({
  imagen: PanelImagen,
  video: PanelVideo,
  audio: PanelAudio,
  metricas: PanelMetricas,
})

// Modos de la interfaz unificada (Etapa 2, specs/etapa2/alcance_etapa2_spec.md §3.4). El asistente de la Etapa 1
// es el modo por defecto; cada modo nuevo tiene su panel en paneles/ y su dueño en specs/etapa2/backlog.md.

export const MODO_ASISTENTE = 'asistente'

export const MODOS = Object.freeze([
  { id: MODO_ASISTENTE, etiqueta: 'ASISTENTE', descripcion: 'Voz, cámara y los 10 modelos de ML' },
  { id: 'imagen', etiqueta: 'IMAGEN', descripcion: 'Clasificar una imagen con los modelos propios', tarea: 'V-07' },
  { id: 'video', etiqueta: 'VIDEO', descripcion: 'Clasificar un video cuadro a cuadro', tarea: 'V-07' },
  { id: 'audio', etiqueta: 'AUDIO', descripcion: 'Grabar o cargar audio y transcribirlo', tarea: 'A-06' },
  { id: 'metricas', etiqueta: 'MÉTRICAS', descripcion: 'Latencias medidas en el servidor', tarea: 'A-07' },
])

export const esModo = (id) => MODOS.some((modo) => modo.id === id)

// Estado global de la sesión (SPEC §1). Los componentes leen con selectores; el motor del núcleo lee con
// useStore.getState() en cada cuadro sin suscribirse.

import { create } from 'zustand'
import { ESTADOS, transicion } from './maquinaNucleo'

export const CONEXION = Object.freeze({ PENDIENTE: 'pendiente', EN_LINEA: 'en_linea', DESCONECTADA: 'desconectada' })

export const useStore = create((set) => ({
  // Núcleo
  nucleo: ESTADOS.APAGADO,
  /** Texto que JARVIS dice o acaba de decir (se muestra bajo el núcleo). */
  habla: '',
  despachar: (evento) => set((s) => ({ nucleo: transicion(s.nucleo, evento) })),
  /** Solo desarrollo (selector y teclas 1–4): fuerza un estado sin pasar por la máquina. */
  forzarNucleo: (nucleo) => set({ nucleo }),
  setHabla: (habla) => set({ habla }),

  // Conexión con la API
  conexion: CONEXION.PENDIENTE,
  version: null,
  latenciaMs: null,
  /** Instante (ms de época) del próximo reintento de salud, o null. */
  proximoReintento: null,
  setConexion: (cambios) => set(cambios),
  setLatencia: (latenciaMs) => set({ latenciaMs }),

  // Modelos
  modelos: [],
  cargandoModelos: false,
  slugSeleccionado: null,
  setModelos: (modelos) =>
    set((s) => ({
      modelos,
      slugSeleccionado:
        s.slugSeleccionado ?? (modelos.find((m) => m.entrenado) ?? modelos[0])?.slug ?? null,
    })),
  setCargandoModelos: (cargandoModelos) => set({ cargandoModelos }),
  seleccionarModelo: (slugSeleccionado) => set({ slugSeleccionado }),

  // Cámara y emoción (fase de flujos)
  camara: { permiso: 'pendiente', ancho: null, alto: null, fps: null },
  microfono: { permiso: 'pendiente' },
  emocion: null,

  // Comando y respuesta
  transcripcion: null,
  respuesta: null,
  historial: [],
}))

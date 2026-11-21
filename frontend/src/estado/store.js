// Estado global de la sesión (SPEC §1). Los componentes leen con selectores; el motor del núcleo lee con
// useStore.getState() en cada cuadro sin suscribirse.

import { create } from 'zustand'
import { callar } from '../audio/voz'
import { REINTENTO_SALUD_MS } from '../configuracion'
import { esModo, MODO_ASISTENTE } from '../paneles/modos'
import { ESTADOS, interrumpeVoz, transicion } from './maquinaNucleo'

export const CONEXION = Object.freeze({ PENDIENTE: 'pendiente', EN_LINEA: 'en_linea', DESCONECTADA: 'desconectada' })

let siguienteId = 1

export const useStore = create((set, get) => ({
  // Núcleo
  nucleo: ESTADOS.APAGADO,
  /** Texto que JARVIS dice o acaba de decir (se muestra bajo el núcleo). */
  habla: '',
  /** Aumenta con cada interacción; un flujo viejo no toca el estado si ya empezó otro. */
  turno: 0,
  despachar: (evento) => {
    const { nucleo } = get()
    if (interrumpeVoz(nucleo, evento)) callar()
    set({ nucleo: transicion(nucleo, evento) })
  },
  /** Empieza una interacción nueva y devuelve su número de turno. */
  nuevoTurno: () => {
    const turno = get().turno + 1
    set({ turno })
    return turno
  },
  /** Solo desarrollo (teclas 1–4): fuerza un estado sin pasar por la máquina. */
  forzarNucleo: (nucleo) => set({ nucleo }),
  setHabla: (habla) => set({ habla }),

  // Modo de la interfaz unificada (Etapa 2, paneles/modos.js)
  modo: MODO_ASISTENTE,
  setModo: (modo) => esModo(modo) && set({ modo }),

  // Conexión con la API
  conexion: CONEXION.PENDIENTE,
  version: null,
  latenciaMs: null,
  /** Instante (ms de época) del próximo reintento de salud, o null. */
  proximoReintento: null,
  setConexion: (cambios) => set(cambios),
  setLatencia: (latenciaMs) => set({ latenciaMs }),
  marcarDesconectada: () =>
    get().conexion !== CONEXION.DESCONECTADA &&
    set({ conexion: CONEXION.DESCONECTADA, proximoReintento: Date.now() + REINTENTO_SALUD_MS }),

  // Modelos
  modelos: [],
  cargandoModelos: false,
  slugSeleccionado: null,
  /** /info por slug: { estado: 'cargando' | 'listo' | 'error', datos, error } */
  infoModelos: {},
  setModelos: (modelos) =>
    set((estado) => ({
      modelos,
      slugSeleccionado:
        estado.slugSeleccionado ?? (modelos.find((candidato) => candidato.entrenado) ?? modelos[0])?.slug ?? null,
    })),
  setCargandoModelos: (cargandoModelos) => set({ cargandoModelos }),
  seleccionarModelo: (slugSeleccionado) => set({ slugSeleccionado }),
  setInfoModelo: (slug, info) => set((estado) => ({ infoModelos: { ...estado.infoModelos, [slug]: info } })),

  // Formularios por slug: { valores, errores }. Se conservan al cambiar de modelo.
  formularios: {},
  setFormulario: (slug, cambios) =>
    set((estado) => ({ formularios: { ...estado.formularios, [slug]: { valores: {}, errores: {}, ...estado.formularios[slug], ...cambios } } })),
  setValorCampo: (slug, nombre, valor) =>
    set((estado) => {
      const actual = estado.formularios[slug] ?? { valores: {}, errores: {} }
      const { [nombre]: _corregido, ...errores } = actual.errores
      return { formularios: { ...estado.formularios, [slug]: { valores: { ...actual.valores, [nombre]: valor }, errores } } }
    }),

  // Cámara y emoción (SPEC §8, flujo 1)
  camara: { permiso: 'pendiente', ancho: null, alto: null, fps: null },
  microfono: { permiso: 'pendiente' },
  /** Último análisis: { cantidad, rostros, principal, dominante } (dominante null si no hubo rostro). */
  emocion: null,
  /** estado: 'inactivo' | 'activo' | 'desarrollo' (501) | 'cuota' (502 de Gemini); proximo: ms de época o null. */
  analisis: { estado: 'inactivo', proximo: null },
  setCamara: (cambios) => set((estado) => ({ camara: { ...estado.camara, ...cambios } })),
  setMicrofono: (cambios) => set((estado) => ({ microfono: { ...estado.microfono, ...cambios } })),
  setEmocion: (emocion) => set({ emocion }),
  setAnalisis: (cambios) => set((estado) => ({ analisis: { ...estado.analisis, ...cambios } })),

  // Comando, respuesta e historial
  /** Texto del campo de comando (las sugerencias de «PRUEBA CON» lo llenan). */
  comandoBorrador: '',
  setComandoBorrador: (comandoBorrador) => set({ comandoBorrador }),
  /** { texto, confianza } de la última transcripción (confianza null si el comando fue escrito). */
  transcripcion: null,
  setTranscripcion: (transcripcion) => set({ transcripcion }),
  /** { slug, nombre, hora, texto, corto, prediccion, probabilidades, aviso, sugerencias } */
  respuesta: null,
  historial: [],
  setRespuesta: (respuesta) => set({ respuesta }),
  agregarHistorial: (entrada) => set((estado) => ({ historial: [{ id: siguienteId++, ...entrada }, ...estado.historial] })),

  // Aviso (toast) en la zona del núcleo
  aviso: null,
  mostrarAviso: (texto, tono = 'ambar') => set({ aviso: { id: siguienteId++, texto, tono } }),
  cerrarAviso: (id) => set((estado) => (estado.aviso?.id === id ? { aviso: null } : {})),
}))

// Máquina de estados del núcleo (SPEC §2). Pura: no conoce React, audio ni la API.
// Un evento que no aplica al estado actual se ignora y devuelve el mismo estado.

export const ESTADOS = Object.freeze({
  APAGADO: 'apagado',
  ARRANCANDO: 'arrancando',
  REPOSO: 'reposo',
  ESCUCHANDO: 'escuchando',
  PENSANDO: 'pensando',
  HABLANDO: 'hablando',
})

export const EVENTOS = Object.freeze({
  ENCENDER: 'ENCENDER',
  OMITIR: 'OMITIR',
  SALUDAR: 'SALUDAR',
  PULSAR_MIC: 'PULSAR_MIC',
  SOLTAR_MIC: 'SOLTAR_MIC',
  CANCELAR_MIC: 'CANCELAR_MIC',
  ENVIAR_TEXTO: 'ENVIAR_TEXTO',
  EJECUTAR_MODELO: 'EJECUTAR_MODELO',
  RESPONDER: 'RESPONDER',
  FALLAR: 'FALLAR',
  VOZ_TERMINADA: 'VOZ_TERMINADA',
  INTERRUMPIR: 'INTERRUMPIR',
  REINICIAR: 'REINICIAR',
})

const { APAGADO, ARRANCANDO, REPOSO, ESCUCHANDO, PENSANDO, HABLANDO } = ESTADOS
const E = EVENTOS

const TABLA = {
  [APAGADO]: { [E.ENCENDER]: ARRANCANDO, [E.OMITIR]: REPOSO },
  [ARRANCANDO]: { [E.SALUDAR]: HABLANDO, [E.OMITIR]: REPOSO },
  [REPOSO]: { [E.PULSAR_MIC]: ESCUCHANDO, [E.ENVIAR_TEXTO]: PENSANDO, [E.EJECUTAR_MODELO]: PENSANDO, [E.REINICIAR]: APAGADO },
  [ESCUCHANDO]: { [E.SOLTAR_MIC]: PENSANDO, [E.CANCELAR_MIC]: REPOSO },
  [PENSANDO]: { [E.RESPONDER]: HABLANDO, [E.FALLAR]: HABLANDO },
  [HABLANDO]: { [E.VOZ_TERMINADA]: REPOSO, [E.INTERRUMPIR]: REPOSO },
}

// Eventos que, en `hablando`, primero cortan la voz (INTERRUMPIR) y luego se aplican desde `reposo`.
// Así el micrófono nunca graba mientras JARVIS habla, y REINICIAR (sin uso en la interfaz) cortaría el saludo o la respuesta.
const INTERRUMPEN = new Set([E.PULSAR_MIC, E.ENVIAR_TEXTO, E.EJECUTAR_MODELO, E.REINICIAR])

/** Siguiente estado del núcleo. */
export function transicion(estado, evento) {
  if (estado === HABLANDO && INTERRUMPEN.has(evento)) {
    return transicion(transicion(estado, E.INTERRUMPIR), evento)
  }
  return TABLA[estado]?.[evento] ?? estado
}

/** Indica si el evento corta la voz de JARVIS en el estado dado (quien despacha debe llamar a `callar()`). */
export const interrumpeVoz = (estado, evento) =>
  estado === HABLANDO && (evento === E.INTERRUMPIR || INTERRUMPEN.has(evento))

/** El usuario puede interactuar (micrófono, comandos, formulario) solo después del arranque y sin estar pensando. */
export const aceptaEntrada = (estado) => estado === REPOSO || estado === HABLANDO

/** Estados que se dibujan en el núcleo; apagado y arrancando se ven como reposo. */
export const estadoVisual = (estado) => (estado === APAGADO || estado === ARRANCANDO ? REPOSO : estado)

export const ROTULOS = Object.freeze({
  [APAGADO]: { etiqueta: 'APAGADO', descripcion: 'SIN ENERGÍA' },
  [ARRANCANDO]: { etiqueta: 'INICIANDO', descripcion: 'SECUENCIA DE ARRANQUE' },
  [REPOSO]: { etiqueta: 'REPOSO', descripcion: 'EN ESPERA' },
  [ESCUCHANDO]: { etiqueta: 'ESCUCHANDO', descripcion: 'CAPTANDO VOZ' },
  [PENSANDO]: { etiqueta: 'PENSANDO', descripcion: 'PROCESANDO' },
  [HABLANDO]: { etiqueta: 'HABLANDO', descripcion: 'RESPONDIENDO' },
})

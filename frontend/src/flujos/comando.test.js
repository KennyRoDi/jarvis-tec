// Flujos de comando y emoción (SPEC §8, flujos 1–3, y §6) con la API, la voz y la grabadora simuladas.

import { beforeEach, describe, expect, it, vi } from 'vitest'

const api = vi.hoisted(() => ({
  interpretarComando: vi.fn(),
  transcribir: vi.fn(),
  predecir: vi.fn(),
  infoModelo: vi.fn(),
  detectarEmocion: vi.fn(),
}))
const grabadora = vi.hoisted(() => ({ audio: null }))

vi.mock('../api/cliente', async () => {
  const errores = await import('../api/errores')
  return { ...api, ApiError: errores.ApiError, SIN_CONEXION: errores.SIN_CONEXION }
})
vi.mock('../audio/voz', () => ({ hablar: vi.fn(async () => {}), callar: vi.fn() }))
vi.mock('../audio/contexto', () => ({ activarContexto: vi.fn(async () => null), obtenerContexto: () => null }))
vi.mock('../audio/fuenteNivel', () => ({ crearOrigenMicrofono: () => null, usarOrigen: vi.fn(), soltarOrigen: vi.fn() }))
vi.mock('../audio/grabadora', () => ({
  iniciarGrabacion: vi.fn(async () => ({ detener: async () => grabadora.audio, cancelar: () => {} })),
}))
vi.mock('./medios', async (original) => ({ ...(await original()), obtenerStream: vi.fn(async () => ({})) }))

const { ApiError } = await import('../api/errores')
const { hablar } = await import('../audio/voz')
const { ESTADOS } = await import('../estado/maquinaNucleo')
const { useStore } = await import('../estado/store')
const { empezarEscucha, enviarTexto, NO_TE_ESCUCHE, reiniciarEscucha, terminarEscucha } = await import('./comando')
const { analizarEmocion, ESTADOS_ANALISIS, registrarCaptura, reiniciarAnalisis } = await import('./emocion')

const INICIAL = useStore.getState()

const MODELOS = [
  { id: 'modelo_01_bitcoin', slug: 'bitcoin', nombre: 'Predicción del precio del Bitcoin', entrenado: true, comandos: ['precio del bitcoin'] },
  { id: 'modelo_03_vino', slug: 'vino', nombre: 'Clasificación de la calidad del vino', entrenado: true, comandos: ['calidad del vino'] },
  { id: 'modelo_02_autos', slug: 'autos', nombre: 'Precio de un auto', entrenado: false, comandos: ['precio de un auto'] },
]
const INFO = {
  bitcoin: {
    esquema_entrada: { type: 'object', properties: { dias_adelante: { type: 'integer', minimum: 1, maximum: 7, default: 1 } }, required: [] },
    entrada_ejemplo: { dias_adelante: 1 },
  },
  vino: {
    esquema_entrada: {
      type: 'object',
      properties: { alcohol: { type: 'number', minimum: 8, maximum: 15 }, ph: { type: 'number', minimum: 2.7, maximum: 4 } },
      required: ['alcohol', 'ph'],
    },
    entrada_ejemplo: { alcohol: 10.5, ph: 3.2 },
  },
}

const reconocido = (modelo, parametros = {}, respuesta_texto = 'Consultando el modelo.') =>
  ({ reconocido: true, modelo, parametros, emocion: null, respuesta_texto })

beforeEach(() => {
  vi.clearAllMocks()
  reiniciarEscucha()
  reiniciarAnalisis()
  useStore.setState({ ...INICIAL, nucleo: ESTADOS.REPOSO, modelos: MODELOS }, true)
  api.infoModelo.mockImplementation(async (slug) => INFO[slug])
  api.predecir.mockResolvedValue({ modelo: 'bitcoin', prediccion: 89.72, unidad: 'USD', probabilidades: null, texto: 'El precio estimado es 89.72 USD.' })
  grabadora.audio = new Blob(['RIFF'], { type: 'audio/wav' })
})

describe('comando escrito', () => {
  it('con parámetros completos predice y lee respuesta_texto y luego el texto', async () => {
    api.interpretarComando.mockResolvedValue(reconocido('bitcoin', { dias_adelante: 2 }, 'Consultando el bitcoin.'))
    expect(await enviarTexto('JarvisTEC precio del bitcoin pasado mañana')).toBe(true)

    expect(api.interpretarComando).toHaveBeenCalledWith('JarvisTEC precio del bitcoin pasado mañana', null)
    expect(api.predecir).toHaveBeenCalledWith('bitcoin', { dias_adelante: 2 })
    expect(hablar).toHaveBeenLastCalledWith('Consultando el bitcoin. El precio estimado es 89.72 USD.')
    const estado = useStore.getState()
    expect(estado.slugSeleccionado).toBe('bitcoin')
    expect(estado.respuesta.corto).toBe('89.72 USD')
    expect(estado.historial[0]).toMatchObject({ comando: 'JarvisTEC precio del bitcoin pasado mañana', resultado: '89.72 USD', aviso: false })
    expect(estado.transcripcion).toEqual({ texto: 'JarvisTEC precio del bitcoin pasado mañana', confianza: null })
    expect(estado.nucleo).toBe(ESTADOS.REPOSO)
  })

  it('si faltan campos requeridos abre el formulario prellenado sin predecir', async () => {
    api.interpretarComando.mockResolvedValue(reconocido('vino', { ph: 3.5 }))
    await enviarTexto('calidad del vino')

    expect(api.predecir).not.toHaveBeenCalled()
    const estado = useStore.getState()
    expect(estado.slugSeleccionado).toBe('vino')
    expect(estado.formularios.vino.valores).toEqual({ alcohol: '10.5', ph: '3.5' })
    expect(estado.respuesta).toMatchObject({ slug: 'vino', corto: 'Formulario abierto', aviso: false })
    expect(hablar.mock.calls[0][0]).toContain('Completa los datos del formulario')
  })

  it('no reconocido: respuesta ámbar con 2 sugerencias de modelos entrenados', async () => {
    api.interpretarComando.mockResolvedValue({ reconocido: false, modelo: null, parametros: {}, emocion: null, respuesta_texto: 'No entendí el comando.' })
    await enviarTexto('cuéntame un chiste')

    const estado = useStore.getState()
    expect(estado.respuesta).toMatchObject({ aviso: true, corto: 'No reconocido', texto: 'No entendí el comando.' })
    expect(estado.respuesta.sugerencias).toEqual(['JarvisTEC precio del bitcoin', 'JarvisTEC calidad del vino'])
    expect(estado.historial[0]).toMatchObject({ resultado: 'No reconocido', aviso: true })
    expect(hablar).toHaveBeenCalledWith('No entendí el comando.')
  })

  it('un modelo no entrenado se informa como pendiente', async () => {
    api.interpretarComando.mockResolvedValue(reconocido('autos'))
    await enviarTexto('precio de un auto')
    expect(api.predecir).not.toHaveBeenCalled()
    expect(useStore.getState().respuesta).toMatchObject({ aviso: true, corto: 'Modelo pendiente' })
  })

  it('no se envía vacío ni mientras JARVIS piensa', async () => {
    expect(await enviarTexto('   ')).toBe(false)
    useStore.setState({ nucleo: ESTADOS.PENSANDO })
    expect(await enviarTexto('precio del bitcoin')).toBe(false)
    expect(api.interpretarComando).not.toHaveBeenCalled()
  })

  it('usa la última emoción válida', async () => {
    useStore.setState({ emocion: { cantidad: 1, rostros: [], principal: null, dominante: 'tristeza' } })
    api.interpretarComando.mockResolvedValue(reconocido('bitcoin'))
    await enviarTexto('precio del bitcoin')
    expect(api.interpretarComando).toHaveBeenCalledWith('precio del bitcoin', 'tristeza')
  })
})

describe('comando de voz', () => {
  const rostro = (emocion) => ({ rectangulo: { x: 0, y: 0, ancho: 10, alto: 10 }, emocion_dominante: emocion, puntajes: {} })

  it('graba, transcribe y envía la emoción del análisis lanzado al pulsar', async () => {
    registrarCaptura(async () => new Blob(['jpg']))
    api.detectarEmocion.mockResolvedValue({ cantidad: 1, rostros: [rostro('felicidad')] })
    api.transcribir.mockResolvedValue({ texto: 'precio del bitcoin para mañana', confianza: 0.93, idioma: 'es-CR' })
    api.interpretarComando.mockResolvedValue(reconocido('bitcoin', { dias_adelante: 1 }))

    await empezarEscucha()
    expect(useStore.getState().nucleo).toBe(ESTADOS.ESCUCHANDO)
    expect(api.detectarEmocion).toHaveBeenCalledTimes(1)
    await terminarEscucha()

    expect(api.transcribir).toHaveBeenCalledWith(grabadora.audio)
    expect(useStore.getState().transcripcion).toEqual({ texto: 'precio del bitcoin para mañana', confianza: 0.93 })
    expect(api.interpretarComando).toHaveBeenCalledWith('precio del bitcoin para mañana', 'felicidad')
    expect(api.predecir).toHaveBeenCalledWith('bitcoin', { dias_adelante: 1 })
  })

  it('audio sin texto: JARVIS pide repetir y no interpreta nada', async () => {
    api.transcribir.mockResolvedValue({ texto: '', confianza: 0, idioma: 'es-CR' })
    await empezarEscucha()
    await terminarEscucha()
    expect(hablar).toHaveBeenCalledWith(NO_TE_ESCUCHE)
    expect(api.interpretarComando).not.toHaveBeenCalled()
  })

  it('grabación demasiado corta: vuelve a reposo con aviso y no transcribe', async () => {
    grabadora.audio = null
    await empezarEscucha()
    await terminarEscucha()
    expect(api.transcribir).not.toHaveBeenCalled()
    expect(useStore.getState().nucleo).toBe(ESTADOS.REPOSO)
    expect(useStore.getState().aviso.texto).toBe('Mantén presionado mientras hablas.')
  })

  it('un 502 de la transcripción se informa como falla del servicio de voz', async () => {
    api.transcribir.mockRejectedValue(new ApiError(502, { codigo: 'SERVICIO_EXTERNO', mensaje: 'Azure Speech respondió 401.' }))
    await empezarEscucha()
    await terminarEscucha()
    expect(useStore.getState().respuesta).toMatchObject({ texto: 'Falló el servicio de voz.', aviso: true })
  })

  it('pulsar mientras JARVIS habla lo interrumpe y graba', async () => {
    useStore.setState({ nucleo: ESTADOS.HABLANDO })
    await empezarEscucha()
    expect(useStore.getState().nucleo).toBe(ESTADOS.ESCUCHANDO)
  })

  it('micrófono denegado: CANCELAR_MIC, permiso denegado y aviso', async () => {
    const medios = await import('./medios')
    medios.obtenerStream.mockRejectedValueOnce(Object.assign(new Error('no'), { name: 'NotAllowedError' }))
    await empezarEscucha()
    const estado = useStore.getState()
    expect(estado.nucleo).toBe(ESTADOS.REPOSO)
    expect(estado.microfono.permiso).toBe('denegado')
    expect(estado.aviso.texto).toContain('Usa el teclado')
  })
})

describe('análisis de emoción', () => {
  beforeEach(() => registrarCaptura(async () => new Blob(['jpg'])))

  it('guarda el rostro de mayor área como principal', async () => {
    api.detectarEmocion.mockResolvedValue({
      cantidad: 2,
      rostros: [
        { rectangulo: { x: 0, y: 0, ancho: 20, alto: 20 }, emocion_dominante: 'enojo', puntajes: {} },
        { rectangulo: { x: 50, y: 0, ancho: 90, alto: 90 }, emocion_dominante: 'sorpresa', puntajes: {} },
      ],
    })
    expect(await analizarEmocion()).toBe('sorpresa')
    expect(useStore.getState().emocion.principal.emocion_dominante).toBe('sorpresa')
  })

  it('sin rostro la emoción para el comando es null', async () => {
    useStore.setState({ emocion: { cantidad: 1, rostros: [], principal: null, dominante: 'felicidad' } })
    api.detectarEmocion.mockResolvedValue({ cantidad: 0, rostros: [] })
    expect(await analizarEmocion()).toBeNull()
  })

  it('un 501 pausa el análisis (no vuelve a llamar)', async () => {
    api.detectarEmocion.mockRejectedValue(new ApiError(501, { codigo: 'NO_IMPLEMENTADO', mensaje: 'No configurado.' }))
    await analizarEmocion()
    expect(useStore.getState().analisis.estado).toBe(ESTADOS_ANALISIS.DESARROLLO)
    await analizarEmocion()
    expect(api.detectarEmocion).toHaveBeenCalledTimes(1)
  })

  it('un 502 con motivo cuota pausa con «límite diario»', async () => {
    api.detectarEmocion.mockRejectedValue(
      new ApiError(502, { codigo: 'SERVICIO_EXTERNO', mensaje: 'Límite gratuito de Gemini alcanzado', detalle: { motivo: 'cuota' } }),
    )
    await analizarEmocion()
    expect(useStore.getState().analisis.estado).toBe(ESTADOS_ANALISIS.CUOTA)
  })

  it('otro 502 avisa una vez y sigue intentando', async () => {
    api.detectarEmocion.mockRejectedValue(new ApiError(502, { codigo: 'SERVICIO_EXTERNO', mensaje: 'Azure Face falló.' }))
    await analizarEmocion()
    expect(useStore.getState().aviso.texto).toBe('Falló el servicio de visión.')
    useStore.getState().cerrarAviso(useStore.getState().aviso.id)
    await analizarEmocion()
    expect(useStore.getState().aviso).toBeNull()
    expect(api.detectarEmocion).toHaveBeenCalledTimes(2)
    expect(useStore.getState().analisis.estado).not.toBe(ESTADOS_ANALISIS.CUOTA)
  })
})

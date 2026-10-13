// Comandos de voz y escritos (SPEC §8, flujos 2 y 3):
//   voz:    pulsar → grabar (WAV) + análisis de emoción extra → soltar → transcribir → procesarComando
//   texto:  Enter → procesarComando con la última emoción
//   procesarComando: interpretarComando → si los parámetros completan los `required`, predecir y leer
//   respuesta_texto + texto; si no, abrir el formulario prellenado. No reconocido → ámbar con sugerencias.

import { ApiError, interpretarComando, transcribir } from '../api/cliente'
import { activarContexto } from '../audio/contexto'
import { crearOrigenMicrofono, soltarOrigen, usarOrigen } from '../audio/fuenteNivel'
import { iniciarGrabacion } from '../audio/grabadora'
import { aceptaEntrada, EVENTOS } from '../estado/maquinaNucleo'
import { useStore } from '../estado/store'
import { cargarInfo } from '../hooks/useInfoModelo'
import { sugerenciasDeComandos } from '../utilidades/comandos'
import { camposDesdeEsquema, parametrosCompletos, valoresIniciales } from '../utilidades/esquema'
import { formularioValido, predecirYResponder } from './ejecutarModelo'
import { analizarEmocion, emocionActual } from './emocion'
import { conLimite, obtenerStream, PERMISOS, permisoDesdeError } from './medios'
import { decir, horaActual, informarError } from './respuestas'

/** Lo más que se espera al análisis de emoción lanzado al pulsar antes de enviar el comando sin él. */
export const ESPERA_EMOCION_MS = 4000
export const NO_TE_ESCUCHE = 'No te escuché bien. ¿Puedes repetirlo?'

const vigente = (turno) => useStore.getState().turno === turno

/** Escucha en curso: { turno, emocion, grabacion, origen }. */
let escucha = null

export const escuchando = () => escucha !== null

/** Pulsar el micrófono: interrumpe a JARVIS si habla, lanza el análisis de emoción y empieza a grabar. */
export async function empezarEscucha() {
  const estado = useStore.getState()
  if (escucha || !aceptaEntrada(estado.nucleo)) return
  const turno = estado.nuevoTurno()
  estado.despachar(EVENTOS.PULSAR_MIC)
  estado.setHabla('')

  const actual = { turno, emocion: analizarEmocion(), origen: null }
  escucha = actual
  actual.grabacion = (async () => {
    await activarContexto()
    const stream = await obtenerStream('audio')
    useStore.getState().setMicrofono({ permiso: PERMISOS.CONCEDIDO })
    actual.origen = crearOrigenMicrofono(stream)
    usarOrigen(actual.origen)
    return iniciarGrabacion(stream, { alLimite: terminarEscucha })
  })()

  try {
    await actual.grabacion
  } catch (error) {
    if (escucha === actual) escucha = null
    soltarOrigen(actual.origen)
    const permiso = permisoDesdeError(error)
    const { setMicrofono, despachar, mostrarAviso } = useStore.getState()
    setMicrofono({ permiso })
    despachar(EVENTOS.CANCELAR_MIC)
    mostrarAviso(permiso === PERMISOS.DENEGADO ? 'Permiso de micrófono denegado. Usa el teclado.' : 'No se pudo usar el micrófono.')
  }
}

/** Soltar el micrófono (o el corte de 15 s): transcribe y procesa el comando. */
export async function terminarEscucha() {
  const actual = escucha
  if (!actual) return
  escucha = null

  let grabacion
  try {
    grabacion = await actual.grabacion
  } catch {
    return // empezarEscucha ya informó el error
  }
  const audio = await grabacion.detener()
  soltarOrigen(actual.origen)
  if (!vigente(actual.turno)) return

  const estado = useStore.getState()
  if (!audio) {
    estado.despachar(EVENTOS.CANCELAR_MIC)
    estado.mostrarAviso('Mantén presionado mientras hablas.')
    return
  }
  estado.despachar(EVENTOS.SOLTAR_MIC)

  let resultado
  try {
    resultado = await transcribir(audio)
  } catch (error) {
    await informarError(actual.turno, error, { comando: 'Comando de voz', servicio: 'voz' })
    return
  }
  if (!vigente(actual.turno)) return

  const texto = resultado.texto?.trim() ?? ''
  useStore.getState().setTranscripcion({ texto, confianza: resultado.confianza ?? 0 })
  if (!texto) {
    await decir(actual.turno, NO_TE_ESCUCHE, EVENTOS.FALLAR)
    return
  }
  const emocion = await conLimite(actual.emocion, ESPERA_EMOCION_MS, emocionActual())
  await procesarComando(actual.turno, texto, emocion)
}

/** Comando escrito (Enter). Devuelve false si no se pudo enviar (vacío o JARVIS pensando). */
export async function enviarTexto(texto) {
  const limpio = texto.trim()
  const estado = useStore.getState()
  if (!limpio || !aceptaEntrada(estado.nucleo)) return false
  const turno = estado.nuevoTurno()
  estado.despachar(EVENTOS.ENVIAR_TEXTO)
  estado.setHabla('')
  estado.setTranscripcion({ texto: limpio, confianza: null })
  await procesarComando(turno, limpio, emocionActual())
  return true
}

/** Valores del formulario de `slug` con los `parametros` del comando encima (en el formato de los <input>). */
function prellenar(slug, info, parametros) {
  const estado = useStore.getState()
  const campos = camposDesdeEsquema(info.esquema_entrada)
  const base = estado.formularios[slug]?.valores ?? valoresIniciales(campos, info.entrada_ejemplo)
  const desdeComando = valoresIniciales(campos, {}, parametros)
  const dichos = Object.fromEntries(Object.keys(parametros ?? {}).filter((nombre) => nombre in desdeComando).map((nombre) => [nombre, desdeComando[nombre]]))
  estado.setFormulario(slug, { valores: { ...base, ...dichos }, errores: {} })
}

async function noReconocido(turno, texto, respuestaTexto) {
  const estado = useStore.getState()
  const hora = horaActual()
  const sugerencias = sugerenciasDeComandos(estado.modelos, { desde: estado.historial.length })
  estado.setRespuesta({ slug: null, nombre: 'Comando', hora, texto: respuestaTexto, corto: 'No reconocido', aviso: true, sugerencias })
  estado.agregarHistorial({ hora, comando: texto, resultado: 'No reconocido', aviso: true })
  await decir(turno, respuestaTexto)
}

/** Interpreta `texto` (ya en `pensando`) y ejecuta el modelo o abre su formulario. */
export async function procesarComando(turno, texto, emocion) {
  let interpretacion
  try {
    interpretacion = await interpretarComando(texto, emocion)
  } catch (error) {
    await informarError(turno, error, { comando: texto })
    return
  }
  if (!vigente(turno)) return
  if (!interpretacion.reconocido) {
    await noReconocido(turno, texto, interpretacion.respuesta_texto)
    return
  }

  const estado = useStore.getState()
  const { modelo: slug, parametros = {}, respuesta_texto: prefacio } = interpretacion
  const modelo = estado.modelos.find((candidato) => candidato.slug === slug)
  if (!modelo) {
    await noReconocido(turno, texto, interpretacion.respuesta_texto)
    return
  }
  estado.seleccionarModelo(slug)
  if (!modelo.entrenado) {
    const error = new ApiError(503, { codigo: 'MODELO_NO_ENTRENADO', mensaje: `El modelo '${slug}' aún no ha sido entrenado.` })
    await informarError(turno, error, { slug, nombreModelo: modelo.nombre, comando: texto })
    return
  }

  let info
  try {
    info = await cargarInfo(slug)
  } catch (error) {
    await informarError(turno, error, { slug, nombreModelo: modelo.nombre, comando: texto })
    return
  }
  if (!vigente(turno)) return
  prellenar(slug, info, parametros)

  if (parametrosCompletos(info.esquema_entrada, parametros) && formularioValido(slug)) {
    await predecirYResponder(turno, slug, { comando: texto, prefacio })
    return
  }
  // Faltan datos: el formulario queda abierto y prellenado con lo que se dijo.
  const hora = horaActual()
  const pedido = `${prefacio} Completa los datos del formulario y pulsa «Ejecutar modelo».`
  useStore.getState().setRespuesta({ slug, nombre: modelo.nombre, hora, texto: pedido, corto: 'Formulario abierto', aviso: false })
  useStore.getState().agregarHistorial({ hora, comando: texto, resultado: 'Formulario abierto', aviso: false })
  await decir(turno, pedido)
}

/** Solo para pruebas: olvida la escucha en curso. */
export function reiniciarEscucha() {
  escucha = null
}

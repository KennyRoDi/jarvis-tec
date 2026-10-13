// Flujo «Ejecutar modelo»: valida el formulario, llama a /predecir con los tipos del esquema, muestra la
// respuesta, la agrega al historial y JARVIS la lee (SPEC §8, flujo 4). Los comandos (flujos 2 y 3) reutilizan
// `predecirYResponder` cuando ya están en `pensando`.

import { predecir } from '../api/cliente'
import { aceptaEntrada, EVENTOS } from '../estado/maquinaNucleo'
import { useStore } from '../estado/store'
import { camposDesdeEsquema, convertirEntrada, validarEntrada } from '../utilidades/esquema'
import { resultadoCorto } from '../utilidades/formato'
import { decir, horaActual, informarError } from './respuestas'

/**
 * @param {string} slug
 * @param {{ comando?: string, prefacio?: string }} opciones  `comando`: texto para el historial (por defecto
 *   «Ejecutar «nombre»»); `prefacio`: frase que JARVIS dice antes del resultado (p. ej. respuesta_texto).
 */
export async function ejecutarModelo(slug, { comando, prefacio } = {}) {
  const estado = useStore.getState()
  const modelo = estado.modelos.find((candidato) => candidato.slug === slug)
  const info = estado.infoModelos[slug]?.datos
  if (!modelo || !info || !aceptaEntrada(estado.nucleo)) return
  if (!formularioValido(slug)) return

  const turno = estado.nuevoTurno()
  estado.despachar(EVENTOS.EJECUTAR_MODELO)
  estado.setHabla('')
  await predecirYResponder(turno, slug, { comando, prefacio })
}

/** Valida el formulario de `slug`; si hay errores los marca, avisa y devuelve false. */
export function formularioValido(slug) {
  const estado = useStore.getState()
  const campos = camposDesdeEsquema(estado.infoModelos[slug]?.datos?.esquema_entrada)
  const errores = validarEntrada(campos, estado.formularios[slug]?.valores ?? {})
  if (!Object.keys(errores).length) return true
  estado.setFormulario(slug, { errores })
  estado.mostrarAviso('Revisa los campos marcados en el formulario.')
  return false
}

/**
 * Predice con los valores del formulario de `slug`, muestra la respuesta y JARVIS la lee. Se llama ya en
 * `pensando`, dentro del `turno` de quien empezó la interacción (el formulario o un comando).
 */
export async function predecirYResponder(turno, slug, { comando, prefacio } = {}) {
  const estado = useStore.getState()
  const modelo = estado.modelos.find((candidato) => candidato.slug === slug)
  const campos = camposDesdeEsquema(estado.infoModelos[slug]?.datos?.esquema_entrada)
  const valores = estado.formularios[slug]?.valores ?? {}
  const textoComando = comando ?? `Ejecutar «${modelo.nombre}»`

  let respuesta
  try {
    respuesta = await predecir(slug, convertirEntrada(campos, valores))
  } catch (error) {
    await informarError(turno, error, { slug, nombreModelo: modelo.nombre, comando: textoComando })
    return
  }
  if (useStore.getState().turno !== turno) return

  const hora = horaActual()
  const corto = resultadoCorto(respuesta)
  const { setRespuesta, agregarHistorial } = useStore.getState()
  setRespuesta({ ...respuesta, slug, nombre: modelo.nombre, hora, corto, aviso: false })
  agregarHistorial({ hora, comando: textoComando, resultado: corto, aviso: false })
  await decir(turno, prefacio ? `${prefacio} ${respuesta.texto}` : respuesta.texto)
}

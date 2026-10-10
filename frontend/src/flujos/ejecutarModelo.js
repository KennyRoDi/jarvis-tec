// Flujo «Ejecutar modelo»: valida el formulario, llama a /predecir con los tipos del esquema, muestra la
// respuesta, la agrega al historial y JARVIS la lee (SPEC §8, flujo 4).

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
  const modelo = estado.modelos.find((m) => m.slug === slug)
  const info = estado.infoModelos[slug]?.datos
  if (!modelo || !info || !aceptaEntrada(estado.nucleo)) return

  const campos = camposDesdeEsquema(info.esquema_entrada)
  const valores = estado.formularios[slug]?.valores ?? {}
  const errores = validarEntrada(campos, valores)
  if (Object.keys(errores).length) {
    estado.setFormulario(slug, { errores })
    estado.mostrarAviso('Revisa los campos marcados en el formulario.')
    return
  }

  const turno = estado.nuevoTurno()
  const textoComando = comando ?? `Ejecutar «${modelo.nombre}»`
  estado.despachar(EVENTOS.EJECUTAR_MODELO)
  estado.setHabla('')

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

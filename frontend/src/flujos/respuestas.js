// Piezas comunes de los flujos: que JARVIS diga algo y traducir un ApiError al estado de error del SPEC §6.

import { SIN_CONEXION } from '../api/errores'
import { hablar } from '../audio/voz'
import { EVENTOS } from '../estado/maquinaNucleo'
import { useStore } from '../estado/store'
import { erroresDesdeDetalle } from '../utilidades/esquema'
import { formatearHora } from '../utilidades/formato'

const vigente = (turno) => useStore.getState().turno === turno

export const horaActual = () => formatearHora(new Date())

/** Pasa a «hablando» con `evento` (RESPONDER o FALLAR), lee el texto y vuelve a reposo si nadie interrumpió. */
export async function decir(turno, texto, evento = EVENTOS.RESPONDER) {
  const { despachar, setHabla } = useStore.getState()
  despachar(evento)
  setHabla(texto)
  await hablar(texto)
  if (vigente(turno)) useStore.getState().despachar(EVENTOS.VOZ_TERMINADA)
}

/** Mensaje y resultado corto de historial para un error de la API. `servicio`: «voz» o «visión» (para un 502). */
export function describirError(error, { nombreModelo, servicio } = {}) {
  if (error?.codigo === SIN_CONEXION) return { mensaje: 'Sin conexión con el backend.', corto: 'Sin conexión' }
  switch (error?.status) {
    case 503:
      return {
        mensaje: nombreModelo ? `El modelo «${nombreModelo}» aún no está entrenado.` : 'El modelo aún no está entrenado.',
        corto: 'Modelo pendiente',
      }
    case 501:
      return { mensaje: error.mensaje || 'Esa función todavía está en desarrollo.', corto: 'En desarrollo' }
    case 502:
      return { mensaje: servicio ? `Falló el servicio de ${servicio}.` : error.mensaje || 'Falló un servicio externo.', corto: 'Servicio externo' }
    case 422:
      return { mensaje: 'Revisa los campos marcados en el formulario.', corto: 'Entrada inválida' }
    default:
      return { mensaje: error?.mensaje || 'Ocurrió un error inesperado.', corto: 'Error' }
  }
}

/**
 * Muestra y dice un error (respuesta en ámbar, historial, aviso) y lo refleja en el estado:
 * desconexión → reintento de salud; 422 → campos marcados en el formulario de `slug`.
 */
export async function informarError(turno, error, { slug, nombreModelo, comando, servicio }) {
  if (!vigente(turno)) return
  const estado = useStore.getState()
  const { mensaje, corto } = describirError(error, { nombreModelo, servicio })

  if (error?.codigo === SIN_CONEXION) estado.marcarDesconectada()
  if (error?.status === 422 && slug) estado.setFormulario(slug, { errores: erroresDesdeDetalle(error.detalle) })

  const hora = horaActual()
  estado.setRespuesta({ slug, nombre: nombreModelo ?? 'Comando', hora, texto: mensaje, corto, aviso: true })
  estado.agregarHistorial({ hora, comando, resultado: corto, aviso: true })
  estado.mostrarAviso(mensaje)
  await decir(turno, mensaje, EVENTOS.FALLAR)
}

// Permisos de cámara y micrófono (SPEC §3 y §6). Durante el arranque solo se comprueban: el stream se
// detiene enseguida para no dejar la cámara encendida. La fase de cámara y voz pide su propio stream (el
// permiso ya concedido no vuelve a preguntar).

export const PERMISOS = Object.freeze({
  CONCEDIDO: 'concedido',
  DENEGADO: 'denegado',
  NO_ENCONTRADO: 'no_encontrado',
  NO_DISPONIBLE: 'no_disponible',
  SIN_RESPUESTA: 'sin_respuesta',
})

/** Traduce un error de getUserMedia a un estado de permiso. */
export function permisoDesdeError(error) {
  switch (error?.name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return PERMISOS.DENEGADO
    case 'NotFoundError':
    case 'OverconstrainedError':
    case 'NotReadableError':
      return PERMISOS.NO_ENCONTRADO
    default:
      return PERMISOS.NO_DISPONIBLE
  }
}

/** Resuelve con `alVencer` si `promesa` tarda más de `ms`. */
export function conLimite(promesa, ms, alVencer) {
  let temporizador
  const limite = new Promise((resolver) => {
    temporizador = setTimeout(() => resolver(alVencer), ms)
  })
  return Promise.race([promesa, limite]).finally(() => clearTimeout(temporizador))
}

/**
 * Comprueba el permiso de `tipo` ('video' | 'audio') pidiendo un stream y cerrándolo. Si el usuario no
 * responde en `ms`, devuelve SIN_RESPUESTA (y cierra el stream si llega después).
 */
export async function comprobarPermiso(tipo, ms) {
  if (!navigator.mediaDevices?.getUserMedia) return PERMISOS.NO_DISPONIBLE
  const pedido = navigator.mediaDevices.getUserMedia({ [tipo]: true }).then(
    (stream) => {
      stream.getTracks().forEach((pista) => pista.stop())
      return PERMISOS.CONCEDIDO
    },
    permisoDesdeError,
  )
  return conLimite(pedido, ms, PERMISOS.SIN_RESPUESTA)
}

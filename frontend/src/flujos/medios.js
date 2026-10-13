// Cámara y micrófono (SPEC §3, §6 y §8). Un stream por tipo para toda la sesión: la comprobación del arranque lo
// abre y lo deja guardado, y useCamara / la grabadora lo reutilizan (sin una segunda pausa ni otra pregunta).

export const PERMISOS = Object.freeze({
  CONCEDIDO: 'concedido',
  DENEGADO: 'denegado',
  NO_ENCONTRADO: 'no_encontrado',
  NO_DISPONIBLE: 'no_disponible',
  SIN_RESPUESTA: 'sin_respuesta',
})

/** Restricciones de cada tipo: la cámara a 640×480 ideal (lo que se envía a la API, SPEC §8). */
export const RESTRICCIONES = Object.freeze({
  video: { width: { ideal: 640 }, height: { ideal: 480 } },
  audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
})

const streams = { video: null, audio: null }

const vivo = (stream) => Boolean(stream?.getTracks().some((pista) => pista.readyState === 'live'))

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

/** Resuelve con `alVencer` si `promesa` tarda más de `milisegundos`. */
export function conLimite(promesa, milisegundos, alVencer) {
  let temporizador
  const limite = new Promise((resolver) => {
    temporizador = setTimeout(() => resolver(alVencer), milisegundos)
  })
  return Promise.race([promesa, limite]).finally(() => clearTimeout(temporizador))
}

/** El stream de `tipo` ('video' | 'audio'): el guardado si sigue vivo o uno nuevo. Lanza el error de getUserMedia. */
export async function obtenerStream(tipo) {
  if (vivo(streams[tipo])) return streams[tipo]
  if (!navigator.mediaDevices?.getUserMedia) {
    throw Object.assign(new Error('El navegador no da acceso a la cámara ni al micrófono.'), { name: 'NotSupportedError' })
  }
  const stream = await navigator.mediaDevices.getUserMedia({ [tipo]: RESTRICCIONES[tipo] })
  streams[tipo] = stream
  return stream
}

/** Detiene y olvida el stream de `tipo` (p. ej. la cámara al desmontar su panel). */
export function liberarStream(tipo) {
  streams[tipo]?.getTracks().forEach((pista) => pista.stop())
  streams[tipo] = null
}

/**
 * Comprueba el permiso de `tipo` abriendo su stream, que queda guardado para la sesión. Si el usuario no
 * responde en `milisegundos`, devuelve SIN_RESPUESTA (y el stream se guarda igual si llega después).
 */
export async function comprobarPermiso(tipo, milisegundos) {
  if (!navigator.mediaDevices?.getUserMedia) return PERMISOS.NO_DISPONIBLE
  const pedido = obtenerStream(tipo).then(() => PERMISOS.CONCEDIDO, permisoDesdeError)
  return conLimite(pedido, milisegundos, PERMISOS.SIN_RESPUESTA)
}

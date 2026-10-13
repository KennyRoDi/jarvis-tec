// AudioContext único de la app (SPEC §4). Se crea o reanuda en un gesto del usuario: el clic de encendido o,
// si la intro se saltó, el primer pulso del micrófono.

let contexto = null

/** El AudioContext compartido (lo crea la primera vez), o null si el navegador no tiene Web Audio. */
export function obtenerContexto() {
  if (contexto) return contexto
  const Clase = window.AudioContext || window.webkitAudioContext
  if (!Clase) return null
  contexto = new Clase()
  return contexto
}

/** Crea o reanuda el contexto. Llamar dentro de un gesto del usuario. */
export async function activarContexto() {
  const actual = obtenerContexto()
  if (actual?.state === 'suspended') await actual.resume().catch(() => {})
  return actual
}

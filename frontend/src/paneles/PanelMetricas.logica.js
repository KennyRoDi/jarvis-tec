// Lógica del modo «métricas» (A-07): convierte GET /api/metricas/latencia en filas para la tabla, con el objetivo
// del enunciado (§3.4) cuando lo hay. Se prueba con vitest sin navegador.

export const INTERVALO_MS = 3000

/**
 * Cada operación del contrato (§2) con su nombre y su objetivo, si el enunciado fija uno que se pueda leer de la
 * latencia: audio corto < 5 s; la cámara en vivo a ≥ 5 FPS exige < 200 ms por imagen. El video se mide con su
 * `fps_inferencia` (no con esta latencia, que es la del video completo) y la emoción no tiene objetivo propio.
 */
export const OPERACIONES = Object.freeze({
  'voz.transcribir': { nombre: 'Voz a texto', objetivoMs: 5000, objetivo: '< 5 s por audio corto' },
  'vision.clasificar': { nombre: 'Clasificar imagen', objetivoMs: 200, objetivo: '< 200 ms (5 FPS en vivo)' },
  'vision.emocion': { nombre: 'Emoción (cámara)', objetivoMs: null, objetivo: '—' },
  'vision.video': { nombre: 'Video completo', objetivoMs: null, objetivo: '≥ 5 FPS (ver fps_inferencia)' },
})

/** 'cumple' si el p95 queda bajo el objetivo, 'revisar' si no, 'sin_objetivo' si no hay uno. */
export function estadoObjetivo(operacion, p95Ms) {
  const objetivoMs = OPERACIONES[operacion]?.objetivoMs
  if (typeof objetivoMs !== 'number' || typeof p95Ms !== 'number') return 'sin_objetivo'
  return p95Ms < objetivoMs ? 'cumple' : 'revisar'
}

/** Filas ordenadas como en OPERACIONES (las desconocidas al final) y, dentro, por proveedor. */
export function filasDesdeResumen(respuesta) {
  const orden = Object.keys(OPERACIONES)
  const posicion = (operacion) => (orden.includes(operacion) ? orden.indexOf(operacion) : orden.length)
  return [...(respuesta?.operaciones ?? [])]
    .sort((una, otra) => posicion(una.operacion) - posicion(otra.operacion) || una.proveedor.localeCompare(otra.proveedor))
    .map((fila) => ({
      ...fila,
      nombre: OPERACIONES[fila.operacion]?.nombre ?? fila.operacion,
      objetivo: OPERACIONES[fila.operacion]?.objetivo ?? '—',
      estado: estadoObjetivo(fila.operacion, fila.p95_ms),
    }))
}

/** Total de mediciones (para decir «sin mediciones todavía»). */
export const totalMediciones = (filas) => filas.reduce((suma, fila) => suma + (fila.n ?? 0), 0)

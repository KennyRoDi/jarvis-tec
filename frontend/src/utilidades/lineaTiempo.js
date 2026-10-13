// Línea de tiempo de la secuencia de arranque (SPEC §3), tomada de `bootFrame` en _diseno/JarvisTEC.dc.html.
// Funciones puras de `tiempo` (segundos desde el clic de encendido); la animación solo las aplica al DOM.

/** Progreso lineal 0→1 de `tiempo` entre `inicio` y `fin`. */
export const progresoEntre = (tiempo, inicio, fin) => Math.max(0, Math.min(1, (tiempo - inicio) / (fin - inicio)))

/** Salida cúbica: 1 − (1 − progreso)³. */
export const salidaCubica = (progreso) => 1 - Math.pow(1 - progreso, 3)

export const MOMENTOS = Object.freeze({
  INICIO_REGISTRO: 3,
  INTERVALO_REGISTRO: 0.6,
  TECLEO: 0.42,
  INICIO_CARGA: 8,
  FIN_CARGA: 14,
  INICIO_DESPLIEGUE: 14,
  INTERVALO_DESPLIEGUE: 0.28,
  DURACION_DESPLIEGUE: 0.8,
  INICIO_GLITCH: 0.7,
  FIN_GLITCH: 1.15,
  SALUDO: 18,
  FIN: 20.2,
})

/** Radio máximo (px del lienzo) del círculo que revela la retícula. */
const RADIO_RETICULA = 820

/** Línea horizontal: escala X y opacidad (cruza, parpadea dos veces y se desvanece). */
export function linea(tiempo) {
  let opacidad
  if (tiempo < 0.8) opacidad = 1
  else if (tiempo < 1.5) opacidad = Math.floor((tiempo - 0.8) / 0.175) % 2 === 0 ? 0.12 : 1
  else opacidad = 1 - progresoEntre(tiempo, 1.5, 2.3)
  return { escala: salidaCubica(progresoEntre(tiempo, 0, 0.6)), opacidad }
}

/** Valores de las capas de fondo del arranque en el instante `tiempo`. */
export function capas(tiempo) {
  return {
    radioReticula: Math.round(salidaCubica(progresoEntre(tiempo, 1.2, 3)) * RADIO_RETICULA),
    opacidadReticula: 1 - progresoEntre(tiempo, 3.2, 4.4) * 0.65,
    opacidadSombra: 1 - progresoEntre(tiempo, 2.6, 3.6),
    opacidadBarrido: progresoEntre(tiempo, 1.4, 2),
    opacidadRegistro: 1 - progresoEntre(tiempo, 13.4, 14.4),
    progreso: progresoEntre(tiempo, MOMENTOS.INICIO_CARGA, MOMENTOS.FIN_CARGA),
    opacidadCarga: progresoEntre(tiempo, 8, 8.4) * (1 - progresoEntre(tiempo, 14, 14.6)),
    barras: progresoEntre(tiempo, 12, 13),
    opacidadOmitir: 1 - progresoEntre(tiempo, 16.6, 17.2),
    volumen: 1 - progresoEntre(tiempo, 18, 20),
  }
}

/** Atenuación del beat: entra a los 3 s y se apaga entre 18 y 19.6 s. */
export const envolventeBeat = (tiempo) => progresoEntre(tiempo, 3, 3.3) * (1 - progresoEntre(tiempo, 18, 19.6))

/** Beat simulado (sin MP3): un pulso exponencial cada 0.5 s desde los 3 s. */
export const beatSimulado = (tiempo) => (tiempo < 3 ? 0 : Math.exp(-((tiempo - 3) % 0.5) * 9))

/** Momento en que empieza a teclearse la línea `numeroLinea` del registro. */
export const inicioLinea = (numeroLinea) => MOMENTOS.INICIO_REGISTRO + numeroLinea * MOMENTOS.INTERVALO_REGISTRO

/** Caracteres visibles de la línea `numeroLinea` de `largo` caracteres (−1 si aún no empieza). */
export function caracteresVisibles(tiempo, numeroLinea, largo) {
  const inicio = inicioLinea(numeroLinea)
  if (tiempo < inicio) return -1
  return Math.floor(Math.min(1, (tiempo - inicio) / MOMENTOS.TECLEO) * largo)
}

/** Cursor parpadeante a 2.5 Hz (tiempo real, no congelado). */
export const cursorVisible = (tiempoReal) => Math.floor(tiempoReal * 2.5) % 2 === 0

/**
 * Despliegue del panel `indicePanel`: sale del centro del núcleo (`desplazamientoX`, `desplazamientoY` en px del lienzo), escalonado
 * 0.28 s, con translate + scale 0.15→1 en 0.8 s (ease-out) y un glitch entre 0.7 y 1.15 s.
 * Devuelve null cuando ya terminó (se limpian los estilos) y { oculto: true } antes de empezar.
 */
export function despliegue(tiempo, indicePanel, { desplazamientoX, desplazamientoY }, aleatorio = Math.random) {
  const desde = MOMENTOS.INICIO_DESPLIEGUE + indicePanel * MOMENTOS.INTERVALO_DESPLIEGUE
  const transcurrido = tiempo - desde
  const avance = Math.max(0, Math.min(1, transcurrido / MOMENTOS.DURACION_DESPLIEGUE))
  if (avance <= 0) return { oculto: true }
  if (transcurrido >= MOMENTOS.FIN_GLITCH) return null
  const suavizado = salidaCubica(avance)
  let posicionX = desplazamientoX * (1 - suavizado)
  const posicionY = desplazamientoY * (1 - suavizado)
  let opacidad = Math.min(1, avance * 2.5)
  let glitch = false
  if (transcurrido > MOMENTOS.INICIO_GLITCH) {
    posicionX += (aleatorio() - 0.5) * 10
    opacidad = aleatorio() < 0.3 ? 0.35 : 1
    glitch = true
  }
  return { oculto: false, x: posicionX, y: posicionY, escala: 0.15 + 0.85 * suavizado, opacidad, glitch }
}

/** Momento en que termina el despliegue de `cantidad` elementos. */
export const finDespliegue = (cantidad) =>
  MOMENTOS.INICIO_DESPLIEGUE + (cantidad - 1) * MOMENTOS.INTERVALO_DESPLIEGUE + MOMENTOS.FIN_GLITCH

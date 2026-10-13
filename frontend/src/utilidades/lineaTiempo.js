// Línea de tiempo de la secuencia de arranque (SPEC §3), tomada de `bootFrame` en _diseno/JarvisTEC.dc.html.
// Funciones puras de `t` (segundos desde el clic de encendido); la animación solo las aplica al DOM.

/** Progreso lineal 0→1 de `t` entre `a` y `b`. */
export const seg = (t, a, b) => Math.max(0, Math.min(1, (t - a) / (b - a)))

/** Salida cúbica: 1 − (1 − x)³. */
export const eo = (x) => 1 - Math.pow(1 - x, 3)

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
export function linea(t) {
  let opacidad
  if (t < 0.8) opacidad = 1
  else if (t < 1.5) opacidad = Math.floor((t - 0.8) / 0.175) % 2 === 0 ? 0.12 : 1
  else opacidad = 1 - seg(t, 1.5, 2.3)
  return { escala: eo(seg(t, 0, 0.6)), opacidad }
}

/** Valores de las capas de fondo del arranque en el instante `t`. */
export function capas(t) {
  return {
    radioReticula: Math.round(eo(seg(t, 1.2, 3)) * RADIO_RETICULA),
    opacidadReticula: 1 - seg(t, 3.2, 4.4) * 0.65,
    opacidadSombra: 1 - seg(t, 2.6, 3.6),
    opacidadBarrido: seg(t, 1.4, 2),
    opacidadRegistro: 1 - seg(t, 13.4, 14.4),
    progreso: seg(t, MOMENTOS.INICIO_CARGA, MOMENTOS.FIN_CARGA),
    opacidadCarga: seg(t, 8, 8.4) * (1 - seg(t, 14, 14.6)),
    barras: seg(t, 12, 13),
    opacidadOmitir: 1 - seg(t, 16.6, 17.2),
    volumen: 1 - seg(t, 18, 20),
  }
}

/** Atenuación del beat: entra a los 3 s y se apaga entre 18 y 19.6 s. */
export const envolventeBeat = (t) => seg(t, 3, 3.3) * (1 - seg(t, 18, 19.6))

/** Beat simulado (sin MP3): un pulso exponencial cada 0.5 s desde los 3 s. */
export const beatSimulado = (t) => (t < 3 ? 0 : Math.exp(-((t - 3) % 0.5) * 9))

/** Momento en que empieza a teclearse la línea `i` del registro. */
export const inicioLinea = (i) => MOMENTOS.INICIO_REGISTRO + i * MOMENTOS.INTERVALO_REGISTRO

/** Caracteres visibles de la línea `i` de `largo` caracteres (−1 si aún no empieza). */
export function caracteresVisibles(t, i, largo) {
  const inicio = inicioLinea(i)
  if (t < inicio) return -1
  return Math.floor(Math.min(1, (t - inicio) / MOMENTOS.TECLEO) * largo)
}

/** Cursor parpadeante a 2.5 Hz (tiempo real, no congelado). */
export const cursorVisible = (tiempoReal) => Math.floor(tiempoReal * 2.5) % 2 === 0

/**
 * Despliegue del elemento `i`: sale del centro del núcleo (desplazamiento dx, dy en px del lienzo), escalonado
 * 0.28 s, con translate + scale 0.15→1 en 0.8 s (ease-out) y un glitch entre 0.7 y 1.15 s.
 * Devuelve null cuando ya terminó (se limpian los estilos) y { oculto: true } antes de empezar.
 */
export function despliegue(t, i, { dx, dy }, aleatorio = Math.random) {
  const desde = MOMENTOS.INICIO_DESPLIEGUE + i * MOMENTOS.INTERVALO_DESPLIEGUE
  const transcurrido = t - desde
  const q = Math.max(0, Math.min(1, transcurrido / MOMENTOS.DURACION_DESPLIEGUE))
  if (q <= 0) return { oculto: true }
  if (transcurrido >= MOMENTOS.FIN_GLITCH) return null
  const e = eo(q)
  let x = dx * (1 - e)
  const y = dy * (1 - e)
  let opacidad = Math.min(1, q * 2.5)
  let glitch = false
  if (transcurrido > MOMENTOS.INICIO_GLITCH) {
    x += (aleatorio() - 0.5) * 10
    opacidad = aleatorio() < 0.3 ? 0.35 : 1
    glitch = true
  }
  return { oculto: false, x, y, escala: 0.15 + 0.85 * e, opacidad, glitch }
}

/** Momento en que termina el despliegue de `cantidad` elementos. */
export const finDespliegue = (cantidad) =>
  MOMENTOS.INICIO_DESPLIEGUE + (cantidad - 1) * MOMENTOS.INTERVALO_DESPLIEGUE + MOMENTOS.FIN_GLITCH

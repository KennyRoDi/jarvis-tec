// Motor del núcleo animado en Canvas 2D: port fiel de _diseno/jarvis-core.js (SPEC §9), sin React.
//
// montarNucleo(canvas, leer) dibuja en cada requestAnimationFrame y devuelve la función de limpieza.
// `leer()` → { estado, nivel, arranque }:
//   estado   'reposo' | 'escuchando' | 'pensando' | 'hablando'
//   nivel    0–1 de la fuente de audio (SPEC §4), o null si no hay origen activo
//   arranque { activo, progreso, beat, barras } durante la secuencia de arranque, o null
//
// Capas (R = 0.19 × lado menor): esfera de 640 partículas, malla, anillos a 1.42/1.60/1.80 R, ecualizador
// radial de 128 barras desde 1.98 R, barrido de radar y órbitas (pensando), escala exterior a 0.47 × lado.

import { BARRAS, CLAVES_INTERPOLADAS, K_TRANSICION, ORBITAS, PARAMETROS, PARTICULAS } from './parametrosNucleo'

const TAU = Math.PI * 2
const INCLINACION = 0.38
const DPR_MAXIMO = 2

const limitar = (x) => Math.max(0, Math.min(1, x))
const salidaCubica = (x) => 1 - Math.pow(1 - x, 3)
const cian = (a) => `rgba(70,232,255,${limitar(a)})`
const brillante = (a) => `rgba(200,251,255,${limitar(a)})`

function ruido(x, y, z, t) {
  return (
    (Math.sin(x * 2.7 + t * 1.9) * Math.sin(y * 3.1 - t * 1.3) * Math.sin(z * 2.3 + t * 1.6) +
      0.5 * Math.sin(x * 5.3 - y * 4.1 + t * 2.7) * Math.sin(z * 4.7 + t * 2.2)) /
    1.5
  )
}

/** Puntos de una esfera de Fibonacci y su punto de partida para la espiral de ignición. */
function crearParticulas() {
  const puntos = []
  const origenes = []
  for (let i = 0; i < PARTICULAS; i++) {
    const y = 1 - (i / (PARTICULAS - 1)) * 2
    const r = Math.sqrt(1 - y * y)
    const theta = i * 2.39996
    puntos.push([Math.cos(theta) * r, y, Math.sin(theta) * r])
    origenes.push([Math.random() * TAU, 0.6 + Math.random() * 0.6])
  }
  return { puntos, origenes }
}

function crearOrbitas() {
  return Array.from({ length: ORBITAS }, () => ({
    radio: 1.08 + Math.random() * 0.42,
    velocidad: (0.8 + Math.random() * 1.6) * (Math.random() < 0.5 ? -1 : 1),
    fase: Math.random() * TAU,
    rotacion: Math.random() * Math.PI,
    achatamiento: 0.25 + Math.random() * 0.35,
  }))
}

export function montarNucleo(canvas, leer) {
  const ctx = canvas.getContext('2d')
  const { puntos, origenes } = crearParticulas()
  const barras = new Float32Array(BARRAS)
  const orbitas = crearOrbitas()
  const movimientoReducido = window.matchMedia?.('(prefers-reduced-motion: reduce)')

  const inicial = PARAMETROS[leer().estado] ?? PARAMETROS.reposo
  const actual = Object.fromEntries(CLAVES_INTERPOLADAS.map((clave) => [clave, inicial[clave]]))
  const anillo = [0, 0, 0]
  const velocidadAnillo = inicial.anillos.slice()

  let rotY = 0
  let anguloBarrido = 0
  let amplitud = 0
  // Simulación original de amplitud, solo si no hay origen de audio (p. ej. estados forzados en desarrollo).
  let objetivoSimulado = 0
  let proximoObjetivo = 0
  let palabra = { duracion: 1, pico: 0 }
  let restantePalabra = 0
  let restantePausa = 0
  let objetivoHabla = 0

  let ancho = 0
  let alto = 0
  let dpr = 1
  let ultimo = performance.now()
  const inicio = ultimo
  let cuadro

  function redimensionar() {
    dpr = Math.min(DPR_MAXIMO, window.devicePixelRatio || 1)
    ancho = canvas.clientWidth
    alto = canvas.clientHeight
    canvas.width = Math.round(ancho * dpr)
    canvas.height = Math.round(alto * dpr)
  }
  const observador = new ResizeObserver(redimensionar)
  observador.observe(canvas)
  redimensionar()

  function amplitudSimulada(estado, dt, ahora) {
    if (estado === 'escuchando') {
      if (ahora > proximoObjetivo) {
        objetivoSimulado = Math.random() < 0.15 ? 0.05 : 0.25 + Math.random() * 0.75
        proximoObjetivo = ahora + 90 + Math.random() * 120
      }
      return objetivoSimulado
    }
    // hablando: envolvente por palabra (pico senoidal de 160–460 ms, pausa de 50–190 ms)
    if (restantePalabra > 0) {
      restantePalabra -= dt
      const fase = 1 - restantePalabra / palabra.duracion
      objetivoHabla = Math.sin(Math.PI * Math.min(1, fase)) * palabra.pico * (0.85 + 0.15 * Math.sin(ahora * 0.06))
      if (restantePalabra <= 0) restantePausa = 0.05 + Math.random() * 0.14
    } else if (restantePausa > 0) {
      restantePausa -= dt
      objetivoHabla = 0.06
    } else {
      palabra = { duracion: 0.16 + Math.random() * 0.3, pico: 0.5 + Math.random() * 0.5 }
      restantePalabra = palabra.duracion
    }
    return objetivoHabla
  }

  function actualizarAmplitud(estado, nivel, dt, ahora) {
    if (estado === 'escuchando' || estado === 'hablando') {
      const objetivo = nivel ?? amplitudSimulada(estado, dt, ahora)
      amplitud += (objetivo - amplitud) * Math.min(1, dt * (estado === 'hablando' ? 18 : 9))
    } else if (estado === 'pensando') {
      amplitud += (0.12 + 0.06 * Math.sin(ahora * 0.01) - amplitud) * Math.min(1, dt * 4)
    } else {
      amplitud += (0 - amplitud) * Math.min(1, dt * 3)
    }
  }

  // Dibuja `dibujar` recortado a una cuña de `fraccion` de vuelta desde `angulo`, con un cabezal brillante.
  function cuna(fraccion, angulo, radio, dibujar) {
    if (fraccion <= 0) return
    if (fraccion >= 1) {
      dibujar()
      return
    }
    ctx.save()
    ctx.beginPath()
    ctx.moveTo(ancho / 2, alto / 2)
    ctx.arc(ancho / 2, alto / 2, Math.max(ancho, alto), angulo, angulo + fraccion * TAU)
    ctx.closePath()
    ctx.clip()
    dibujar()
    ctx.restore()
    const fin = angulo + fraccion * TAU
    ctx.fillStyle = brillante(0.95)
    ctx.beginPath()
    ctx.arc(ancho / 2 + Math.cos(fin) * radio, alto / 2 + Math.sin(fin) * radio, 2.5, 0, TAU)
    ctx.fill()
  }

  function dibujarCuadro(ahora) {
    cuadro = requestAnimationFrame(dibujarCuadro)
    const dt = Math.min(0.05, (ahora - ultimo) / 1000)
    ultimo = ahora
    const t = (ahora - inicio) / 1000

    const { estado, nivel, arranque } = leer()
    const P = PARAMETROS[estado] ?? PARAMETROS.reposo
    const k = Math.min(1, dt * K_TRANSICION)
    const enArranque = Boolean(arranque?.activo)
    const progreso = enArranque ? arranque.progreso : 1
    const encendiendo = progreso < 1
    const golpe = enArranque ? (arranque.beat || 0) * (arranque.barras || 0) : 0
    const factorGiro = movimientoReducido?.matches ? 0.5 : 1

    for (const clave of CLAVES_INTERPOLADAS) actual[clave] += (P[clave] - actual[clave]) * k
    const extra = encendiendo ? (1 - progreso) * 4 : 0
    for (let i = 0; i < 3; i++) {
      velocidadAnillo[i] += (P.anillos[i] - velocidadAnillo[i]) * k
      anillo[i] += (velocidadAnillo[i] + extra * (i === 1 ? -1 : 1)) * dt * factorGiro
    }
    rotY += (actual.giro + extra * 0.3) * dt * factorGiro
    anguloBarrido += dt * 3.2 * (0.3 + actual.barrido) * factorGiro
    actualizarAmplitud(estado, nivel, dt, ahora)

    if (!ancho) return
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, ancho, alto)
    if (enArranque && progreso <= 0) return

    const cx = ancho / 2
    const cy = alto / 2
    const S = Math.min(ancho, alto)
    const R = S * 0.19
    const respiro = actual.respiracion * Math.sin((t * TAU) / 4)
    const I = actual.intensidad * (1 + respiro * 0.2) + amplitud * 0.15 + golpe * 0.25

    // Retícula y escala exterior
    ctx.globalCompositeOperation = 'source-over'
    ctx.lineWidth = 1
    ctx.globalAlpha = encendiendo ? limitar((progreso - 0.3) / 0.3) : 1
    const RO = S * 0.47
    ctx.strokeStyle = cian(0.07)
    ctx.beginPath()
    ctx.moveTo(cx - RO, cy)
    ctx.lineTo(cx + RO, cy)
    ctx.moveTo(cx, cy - RO)
    ctx.lineTo(cx, cy + RO)
    ctx.stroke()
    ctx.strokeStyle = cian(0.14)
    ctx.beginPath()
    ctx.arc(cx, cy, RO, 0, TAU)
    ctx.stroke()
    ctx.beginPath()
    for (let i = 0; i < 180; i++) {
      if (i % 15 === 0) continue
      const a = (i / 180) * TAU
      const largo = i % 5 === 0 ? 4 : 2
      ctx.moveTo(cx + Math.cos(a) * RO, cy + Math.sin(a) * RO)
      ctx.lineTo(cx + Math.cos(a) * (RO - largo), cy + Math.sin(a) * (RO - largo))
    }
    ctx.stroke()
    ctx.strokeStyle = cian(0.45)
    ctx.beginPath()
    for (let i = 0; i < 180; i += 15) {
      const a = (i / 180) * TAU
      ctx.moveTo(cx + Math.cos(a) * RO, cy + Math.sin(a) * RO)
      ctx.lineTo(cx + Math.cos(a) * (RO - 9), cy + Math.sin(a) * (RO - 9))
    }
    ctx.stroke()
    ctx.fillStyle = cian(0.4)
    ctx.font = `${Math.max(8, S * 0.018)}px "JetBrains Mono", monospace`
    ctx.textAlign = 'center'
    ctx.textBaseline = 'middle'
    ;['090', '180', '270', '000'].forEach((rotulo, i) => {
      const a = (i * TAU) / 4
      ctx.fillText(rotulo, cx + Math.cos(a) * (RO - 20), cy + Math.sin(a) * (RO - 20))
    })
    ctx.globalAlpha = 1
    ctx.globalCompositeOperation = 'lighter'

    // Barrido de radar (pensando)
    if (actual.barrido > 0.01) {
      const rs = R * 2.3
      if (ctx.createConicGradient) {
        const abertura = 1.2
        const conico = ctx.createConicGradient(anguloBarrido - abertura, cx, cy)
        conico.addColorStop(0, cian(0))
        conico.addColorStop(abertura / TAU, cian(0.3 * actual.barrido))
        conico.addColorStop(abertura / TAU + 0.002, cian(0))
        conico.addColorStop(1, cian(0))
        ctx.fillStyle = conico
        ctx.beginPath()
        ctx.arc(cx, cy, rs, 0, TAU)
        ctx.fill()
      }
      ctx.strokeStyle = brillante(0.7 * actual.barrido)
      ctx.beginPath()
      ctx.moveTo(cx, cy)
      ctx.lineTo(cx + Math.cos(anguloBarrido) * rs, cy + Math.sin(anguloBarrido) * rs)
      ctx.stroke()
    }

    // Punto de ignición
    if (encendiendo) {
      const radioLuz = R * (0.05 + 0.75 * salidaCubica(limitar(progreso / 0.3)))
      const alfaLuz = 0.95 * (1 - limitar((progreso - 0.55) / 0.4) * 0.6)
      const luz = ctx.createRadialGradient(cx, cy, 0, cx, cy, radioLuz)
      luz.addColorStop(0, brillante(alfaLuz))
      luz.addColorStop(0.3, cian(alfaLuz * 0.6))
      luz.addColorStop(1, cian(0))
      ctx.fillStyle = luz
      ctx.beginPath()
      ctx.arc(cx, cy, radioLuz, 0, TAU)
      ctx.fill()
    }

    // Halo
    const radioHalo = R * (1.9 + amplitud * 0.45 + golpe * 0.3)
    const alfaHalo = (0.2 * actual.brillo * (1 + respiro * 0.4) + amplitud * 0.12 + golpe * 0.15) * (encendiendo ? limitar(progreso / 0.4) : 1)
    const halo = ctx.createRadialGradient(cx, cy, 0, cx, cy, radioHalo)
    halo.addColorStop(0, cian(alfaHalo * 1.5))
    halo.addColorStop(0.35, cian(alfaHalo * 0.55))
    halo.addColorStop(1, cian(0))
    ctx.fillStyle = halo
    ctx.fillRect(cx - radioHalo, cy - radioHalo, radioHalo * 2, radioHalo * 2)

    // Esfera: proyección con rotación en Y, inclinación fija y deformación por ruido
    const radioBase = R * (1 + respiro * 0.045 + actual.hinchazon * amplitud + golpe * 0.03)
    const cr = Math.cos(rotY)
    const sr = Math.sin(rotY)
    const ct = Math.cos(INCLINACION)
    const st = Math.sin(INCLINACION)
    const proyectar = (x, y, z) => {
      const d = 1 + actual.deformacion * amplitud * 0.32 * ruido(x, y, z, t * 3) + actual.deformacion * 0.03 * ruido(x * 2, y * 2, z * 2, t)
      const rr = radioBase * d
      const X = x * cr + z * sr
      let Z = -x * sr + z * cr
      const Y = y * ct - Z * st
      Z = y * st + Z * ct
      return [cx + X * rr, cy + Y * rr, Z]
    }

    // Malla: 7 paralelos y 10 meridianos
    ctx.globalAlpha = encendiendo ? limitar((progreso - 0.55) / 0.25) : 1
    if (ctx.globalAlpha > 0) {
      ctx.strokeStyle = cian(0.09 * I)
      ctx.beginPath()
      for (let li = -3; li <= 3; li++) {
        const y = li / 4
        const r = Math.sqrt(1 - y * y)
        for (let j = 0; j <= 40; j++) {
          const a = (j / 40) * TAU
          const p = proyectar(Math.cos(a) * r, y, Math.sin(a) * r)
          if (j) ctx.lineTo(p[0], p[1])
          else ctx.moveTo(p[0], p[1])
        }
      }
      for (let m = 0; m < 10; m++) {
        const a = (m / 10) * Math.PI
        for (let j = 0; j <= 40; j++) {
          const b = (j / 40) * TAU
          const p = proyectar(Math.cos(a) * Math.sin(b), Math.cos(b), Math.sin(a) * Math.sin(b))
          if (j) ctx.lineTo(p[0], p[1])
          else ctx.moveTo(p[0], p[1])
        }
      }
      ctx.stroke()
    }

    // Partículas en 4 niveles de profundidad (espiral desde los bordes durante la ignición)
    const convergencia = encendiendo ? salidaCubica(limitar((progreso - 0.08) / 0.55)) : 1
    ctx.globalAlpha = encendiendo ? limitar((progreso - 0.06) * 6) : 1
    const niveles = [[], [], [], []]
    for (let i = 0; i < PARTICULAS; i++) {
      const p = proyectar(puntos[i][0], puntos[i][1], puntos[i][2])
      if (convergencia < 1) {
        const [anguloInicial, distancia] = origenes[i]
        const a = anguloInicial + (1 - convergencia) * 1.6
        const D = S * distancia
        p[0] = cx + Math.cos(a) * D * (1 - convergencia) + (p[0] - cx) * convergencia
        p[1] = cy + Math.sin(a) * D * (1 - convergencia) + (p[1] - cy) * convergencia
      }
      niveles[Math.min(3, Math.floor((p[2] + 1) * 2))].push(p)
    }
    niveles.forEach((grupo, n) => {
      ctx.fillStyle = n === 3 ? brillante(0.85 * I) : cian((0.18 + n * 0.22) * I)
      const lado = 0.8 + n * 0.5
      ctx.beginPath()
      grupo.forEach((p) => ctx.rect(p[0] - lado / 2, p[1] - lado / 2, lado, lado))
      ctx.fill()
    })
    ctx.globalAlpha = 1
    const centro = ctx.createRadialGradient(cx, cy, 0, cx, cy, radioBase * 0.6)
    centro.addColorStop(0, brillante((0.35 * I + amplitud * 0.2) * (encendiendo ? limitar(progreso / 0.3) : 1)))
    centro.addColorStop(1, brillante(0))
    ctx.fillStyle = centro
    ctx.beginPath()
    ctx.arc(cx, cy, radioBase * 0.6, 0, TAU)
    ctx.fill()

    // Anillos (se trazan durante la ignición)
    const r1 = R * 1.42
    const r2 = R * 1.6
    const r3 = R * 1.8
    const d1 = encendiendo ? limitar((progreso - 0.45) / 0.25) : 1
    const d2 = encendiendo ? limitar((progreso - 0.55) / 0.25) : 1
    const d3 = encendiendo ? limitar((progreso - 0.65) / 0.25) : 1
    cuna(d1, anillo[0], r1, () => {
      ctx.lineWidth = 1
      ctx.strokeStyle = cian(0.5 * I)
      ctx.beginPath()
      ctx.arc(cx, cy, r1, 0, TAU)
      ctx.stroke()
      ctx.beginPath()
      for (let i = 0; i < 72; i++) {
        const a = anillo[0] + (i / 72) * TAU
        const largo = i % 6 === 0 ? 9 : 4
        ctx.moveTo(cx + Math.cos(a) * r1, cy + Math.sin(a) * r1)
        ctx.lineTo(cx + Math.cos(a) * (r1 + largo), cy + Math.sin(a) * (r1 + largo))
      }
      ctx.stroke()
    })
    cuna(d2, -anillo[1], r2, () => {
      ctx.lineWidth = 2.5
      ctx.strokeStyle = cian(0.7 * I)
      for (let i = 0; i < 4; i++) {
        const a = anillo[1] + (i * Math.PI) / 2
        ctx.beginPath()
        ctx.arc(cx, cy, r2, a, a + Math.PI / 2 - 0.35)
        ctx.stroke()
      }
      ctx.lineWidth = 1
      ctx.strokeStyle = cian(0.22 * I)
      ctx.beginPath()
      ctx.arc(cx, cy, r2 + 5, 0, TAU)
      ctx.stroke()
    })
    cuna(d3, anillo[2], r3, () => {
      ctx.lineWidth = 1
      ctx.setLineDash([2, 6])
      ctx.lineDashOffset = -anillo[2] * r3
      ctx.strokeStyle = cian(0.45 * I)
      ctx.beginPath()
      ctx.arc(cx, cy, r3, 0, TAU)
      ctx.stroke()
      ctx.setLineDash([])
      ctx.fillStyle = brillante(0.85 * I)
      for (let i = 0; i < 3; i++) {
        const a = anillo[2] + (i * TAU) / 3
        ctx.save()
        ctx.translate(cx + Math.cos(a) * r3, cy + Math.sin(a) * r3)
        ctx.rotate(a)
        ctx.beginPath()
        ctx.moveTo(-5, -4)
        ctx.lineTo(3, 0)
        ctx.lineTo(-5, 4)
        ctx.closePath()
        ctx.fill()
        ctx.restore()
      }
    })

    // Ecualizador radial
    const rb = R * 1.98
    const largoMaximo = R * 0.9
    for (let i = 0; i < BARRAS; i++) {
      const a = (i / BARRAS) * TAU
      const n = Math.abs(ruido(Math.cos(a) * 1.5, Math.sin(a) * 1.5, 0.3, t * 4))
      const objetivo =
        actual.gananciaBarras * amplitud * (0.3 + 0.7 * n) +
        0.04 +
        0.03 * (respiro + 1) * actual.respiracion * (0.5 + 0.5 * Math.sin(a * 3 + t)) +
        golpe * (0.35 + 0.65 * n) * 0.9
      barras[i] += (objetivo - barras[i]) * Math.min(1, dt * (golpe > barras[i] ? 30 : 14))
    }
    ctx.globalAlpha = encendiendo ? limitar((progreso - 0.72) / 0.15) : 1
    if (ctx.globalAlpha > 0) {
      ctx.lineWidth = Math.max(1.5, S * 0.005)
      ctx.strokeStyle = cian(0.7 * I)
      ctx.beginPath()
      for (let i = 0; i < BARRAS; i++) {
        const a = (i / BARRAS) * TAU - Math.PI / 2
        const largo = 3 + barras[i] * largoMaximo
        ctx.moveTo(cx + Math.cos(a) * rb, cy + Math.sin(a) * rb)
        ctx.lineTo(cx + Math.cos(a) * (rb + largo), cy + Math.sin(a) * (rb + largo))
      }
      ctx.stroke()
      ctx.strokeStyle = brillante(0.7 * I)
      ctx.beginPath()
      for (let i = 0; i < BARRAS; i++) {
        if (barras[i] < 0.45) continue
        const a = (i / BARRAS) * TAU - Math.PI / 2
        const largo = 3 + barras[i] * largoMaximo
        ctx.moveTo(cx + Math.cos(a) * (rb + largo * 0.6), cy + Math.sin(a) * (rb + largo * 0.6))
        ctx.lineTo(cx + Math.cos(a) * (rb + largo), cy + Math.sin(a) * (rb + largo))
      }
      ctx.stroke()
    }
    ctx.globalAlpha = 1

    // Órbitas con estela (pensando)
    if (actual.orbita > 0.01) {
      for (const o of orbitas) {
        o.fase += o.velocidad * dt * (0.4 + actual.orbita * 1.6) * factorGiro
        for (let j = 0; j < 7; j++) {
          const fase = o.fase - j * 0.07 * Math.sign(o.velocidad)
          const ex = Math.cos(fase) * R * o.radio
          const ey = Math.sin(fase) * R * o.radio * o.achatamiento
          const x = cx + ex * Math.cos(o.rotacion) - ey * Math.sin(o.rotacion)
          const y = cy + ex * Math.sin(o.rotacion) + ey * Math.cos(o.rotacion)
          ctx.fillStyle = j ? cian(actual.orbita * 0.5 * (1 - j / 7)) : brillante(actual.orbita * 0.95)
          const lado = j ? 1.4 : 2.2
          ctx.fillRect(x - lado / 2, y - lado / 2, lado, lado)
        }
      }
    }
  }

  cuadro = requestAnimationFrame(dibujarCuadro)
  return function desmontar() {
    cancelAnimationFrame(cuadro)
    observador.disconnect()
  }
}

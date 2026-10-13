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

const limitar = (valor) => Math.max(0, Math.min(1, valor))
const salidaCubica = (valor) => 1 - Math.pow(1 - valor, 3)
const cian = (alfa) => `rgba(70,232,255,${limitar(alfa)})`
const brillante = (alfa) => `rgba(200,251,255,${limitar(alfa)})`

function ruido(puntoX, puntoY, puntoZ, tiempo) {
  return (
    (Math.sin(puntoX * 2.7 + tiempo * 1.9) * Math.sin(puntoY * 3.1 - tiempo * 1.3) * Math.sin(puntoZ * 2.3 + tiempo * 1.6) +
      0.5 * Math.sin(puntoX * 5.3 - puntoY * 4.1 + tiempo * 2.7) * Math.sin(puntoZ * 4.7 + tiempo * 2.2)) /
    1.5
  )
}

/** Puntos de una esfera de Fibonacci y su punto de partida para la espiral de ignición. */
function crearParticulas() {
  const puntos = []
  const origenes = []
  for (let indice = 0; indice < PARTICULAS; indice++) {
    const altura = 1 - (indice / (PARTICULAS - 1)) * 2
    const radioParalelo = Math.sqrt(1 - altura * altura)
    const theta = indice * 2.39996
    puntos.push([Math.cos(theta) * radioParalelo, altura, Math.sin(theta) * radioParalelo])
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
  const contexto = canvas.getContext('2d')
  const { puntos, origenes } = crearParticulas()
  const barras = new Float32Array(BARRAS)
  const orbitas = crearOrbitas()
  const movimientoReducido = window.matchMedia?.('(prefers-reduced-motion: reduce)')

  const inicial = PARAMETROS[leer().estado] ?? PARAMETROS.reposo
  const actual = Object.fromEntries(CLAVES_INTERPOLADAS.map((clave) => [clave, inicial[clave]]))
  const anillo = [0, 0, 0]
  const velocidadAnillo = inicial.anillos.slice()

  let rotacionY = 0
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
  let densidadPixeles = 1
  let ultimo = performance.now()
  const inicio = ultimo
  let cuadro

  function redimensionar() {
    densidadPixeles = Math.min(DPR_MAXIMO, window.devicePixelRatio || 1)
    ancho = canvas.clientWidth
    alto = canvas.clientHeight
    canvas.width = Math.round(ancho * densidadPixeles)
    canvas.height = Math.round(alto * densidadPixeles)
  }
  const observador = new ResizeObserver(redimensionar)
  observador.observe(canvas)
  redimensionar()

  function amplitudSimulada(estado, deltaSegundos, ahora) {
    if (estado === 'escuchando') {
      if (ahora > proximoObjetivo) {
        objetivoSimulado = Math.random() < 0.15 ? 0.05 : 0.25 + Math.random() * 0.75
        proximoObjetivo = ahora + 90 + Math.random() * 120
      }
      return objetivoSimulado
    }
    // hablando: envolvente por palabra (pico senoidal de 160–460 ms, pausa de 50–190 ms)
    if (restantePalabra > 0) {
      restantePalabra -= deltaSegundos
      const fase = 1 - restantePalabra / palabra.duracion
      objetivoHabla = Math.sin(Math.PI * Math.min(1, fase)) * palabra.pico * (0.85 + 0.15 * Math.sin(ahora * 0.06))
      if (restantePalabra <= 0) restantePausa = 0.05 + Math.random() * 0.14
    } else if (restantePausa > 0) {
      restantePausa -= deltaSegundos
      objetivoHabla = 0.06
    } else {
      palabra = { duracion: 0.16 + Math.random() * 0.3, pico: 0.5 + Math.random() * 0.5 }
      restantePalabra = palabra.duracion
    }
    return objetivoHabla
  }

  function actualizarAmplitud(estado, nivel, deltaSegundos, ahora) {
    if (estado === 'escuchando' || estado === 'hablando') {
      const objetivo = nivel ?? amplitudSimulada(estado, deltaSegundos, ahora)
      amplitud += (objetivo - amplitud) * Math.min(1, deltaSegundos * (estado === 'hablando' ? 18 : 9))
    } else if (estado === 'pensando') {
      amplitud += (0.12 + 0.06 * Math.sin(ahora * 0.01) - amplitud) * Math.min(1, deltaSegundos * 4)
    } else {
      amplitud += (0 - amplitud) * Math.min(1, deltaSegundos * 3)
    }
  }

  // Dibuja `dibujar` recortado a una cuña de `fraccion` de vuelta desde `angulo`, con un cabezal brillante.
  function cuna(fraccion, angulo, radio, dibujar) {
    if (fraccion <= 0) return
    if (fraccion >= 1) {
      dibujar()
      return
    }
    contexto.save()
    contexto.beginPath()
    contexto.moveTo(ancho / 2, alto / 2)
    contexto.arc(ancho / 2, alto / 2, Math.max(ancho, alto), angulo, angulo + fraccion * TAU)
    contexto.closePath()
    contexto.clip()
    dibujar()
    contexto.restore()
    const fin = angulo + fraccion * TAU
    contexto.fillStyle = brillante(0.95)
    contexto.beginPath()
    contexto.arc(ancho / 2 + Math.cos(fin) * radio, alto / 2 + Math.sin(fin) * radio, 2.5, 0, TAU)
    contexto.fill()
  }

  function dibujarCuadro(ahora) {
    cuadro = requestAnimationFrame(dibujarCuadro)
    const deltaSegundos = Math.min(0.05, (ahora - ultimo) / 1000)
    ultimo = ahora
    const segundos = (ahora - inicio) / 1000

    const { estado, nivel, arranque } = leer()
    const parametros = PARAMETROS[estado] ?? PARAMETROS.reposo
    const suavizado = Math.min(1, deltaSegundos * K_TRANSICION)
    const enArranque = Boolean(arranque?.activo)
    const progreso = enArranque ? arranque.progreso : 1
    const encendiendo = progreso < 1
    const golpe = enArranque ? (arranque.beat || 0) * (arranque.barras || 0) : 0
    const factorGiro = movimientoReducido?.matches ? 0.5 : 1

    for (const clave of CLAVES_INTERPOLADAS) actual[clave] += (parametros[clave] - actual[clave]) * suavizado
    const extra = encendiendo ? (1 - progreso) * 4 : 0
    for (let indiceAnillo = 0; indiceAnillo < 3; indiceAnillo++) {
      velocidadAnillo[indiceAnillo] += (parametros.anillos[indiceAnillo] - velocidadAnillo[indiceAnillo]) * suavizado
      anillo[indiceAnillo] += (velocidadAnillo[indiceAnillo] + extra * (indiceAnillo === 1 ? -1 : 1)) * deltaSegundos * factorGiro
    }
    rotacionY += (actual.giro + extra * 0.3) * deltaSegundos * factorGiro
    anguloBarrido += deltaSegundos * 3.2 * (0.3 + actual.barrido) * factorGiro
    actualizarAmplitud(estado, nivel, deltaSegundos, ahora)

    if (!ancho) return
    contexto.setTransform(densidadPixeles, 0, 0, densidadPixeles, 0, 0)
    contexto.clearRect(0, 0, ancho, alto)
    if (enArranque && progreso <= 0) return

    const centroX = ancho / 2
    const centroY = alto / 2
    const ladoMenor = Math.min(ancho, alto)
    const radioEsfera = ladoMenor * 0.19
    const respiro = actual.respiracion * Math.sin((segundos * TAU) / 4)
    const intensidad = actual.intensidad * (1 + respiro * 0.2) + amplitud * 0.15 + golpe * 0.25

    // Retícula y escala exterior
    contexto.globalCompositeOperation = 'source-over'
    contexto.lineWidth = 1
    contexto.globalAlpha = encendiendo ? limitar((progreso - 0.3) / 0.3) : 1
    const radioExterior = ladoMenor * 0.47
    contexto.strokeStyle = cian(0.07)
    contexto.beginPath()
    contexto.moveTo(centroX - radioExterior, centroY)
    contexto.lineTo(centroX + radioExterior, centroY)
    contexto.moveTo(centroX, centroY - radioExterior)
    contexto.lineTo(centroX, centroY + radioExterior)
    contexto.stroke()
    contexto.strokeStyle = cian(0.14)
    contexto.beginPath()
    contexto.arc(centroX, centroY, radioExterior, 0, TAU)
    contexto.stroke()
    contexto.beginPath()
    for (let marca = 0; marca < 180; marca++) {
      if (marca % 15 === 0) continue
      const angulo = (marca / 180) * TAU
      const largo = marca % 5 === 0 ? 4 : 2
      contexto.moveTo(centroX + Math.cos(angulo) * radioExterior, centroY + Math.sin(angulo) * radioExterior)
      contexto.lineTo(centroX + Math.cos(angulo) * (radioExterior - largo), centroY + Math.sin(angulo) * (radioExterior - largo))
    }
    contexto.stroke()
    contexto.strokeStyle = cian(0.45)
    contexto.beginPath()
    for (let marca = 0; marca < 180; marca += 15) {
      const angulo = (marca / 180) * TAU
      contexto.moveTo(centroX + Math.cos(angulo) * radioExterior, centroY + Math.sin(angulo) * radioExterior)
      contexto.lineTo(centroX + Math.cos(angulo) * (radioExterior - 9), centroY + Math.sin(angulo) * (radioExterior - 9))
    }
    contexto.stroke()
    contexto.fillStyle = cian(0.4)
    contexto.font = `${Math.max(8, ladoMenor * 0.018)}px "JetBrains Mono", monospace`
    contexto.textAlign = 'center'
    contexto.textBaseline = 'middle'
    ;['090', '180', '270', '000'].forEach((rotulo, indice) => {
      const angulo = (indice * TAU) / 4
      contexto.fillText(rotulo, centroX + Math.cos(angulo) * (radioExterior - 20), centroY + Math.sin(angulo) * (radioExterior - 20))
    })
    contexto.globalAlpha = 1
    contexto.globalCompositeOperation = 'lighter'

    // Barrido de radar (pensando)
    if (actual.barrido > 0.01) {
      const radioBarrido = radioEsfera * 2.3
      if (contexto.createConicGradient) {
        const abertura = 1.2
        const conico = contexto.createConicGradient(anguloBarrido - abertura, centroX, centroY)
        conico.addColorStop(0, cian(0))
        conico.addColorStop(abertura / TAU, cian(0.3 * actual.barrido))
        conico.addColorStop(abertura / TAU + 0.002, cian(0))
        conico.addColorStop(1, cian(0))
        contexto.fillStyle = conico
        contexto.beginPath()
        contexto.arc(centroX, centroY, radioBarrido, 0, TAU)
        contexto.fill()
      }
      contexto.strokeStyle = brillante(0.7 * actual.barrido)
      contexto.beginPath()
      contexto.moveTo(centroX, centroY)
      contexto.lineTo(centroX + Math.cos(anguloBarrido) * radioBarrido, centroY + Math.sin(anguloBarrido) * radioBarrido)
      contexto.stroke()
    }

    // Punto de ignición
    if (encendiendo) {
      const radioLuz = radioEsfera * (0.05 + 0.75 * salidaCubica(limitar(progreso / 0.3)))
      const alfaLuz = 0.95 * (1 - limitar((progreso - 0.55) / 0.4) * 0.6)
      const luz = contexto.createRadialGradient(centroX, centroY, 0, centroX, centroY, radioLuz)
      luz.addColorStop(0, brillante(alfaLuz))
      luz.addColorStop(0.3, cian(alfaLuz * 0.6))
      luz.addColorStop(1, cian(0))
      contexto.fillStyle = luz
      contexto.beginPath()
      contexto.arc(centroX, centroY, radioLuz, 0, TAU)
      contexto.fill()
    }

    // Halo
    const radioHalo = radioEsfera * (1.9 + amplitud * 0.45 + golpe * 0.3)
    const alfaHalo = (0.2 * actual.brillo * (1 + respiro * 0.4) + amplitud * 0.12 + golpe * 0.15) * (encendiendo ? limitar(progreso / 0.4) : 1)
    const halo = contexto.createRadialGradient(centroX, centroY, 0, centroX, centroY, radioHalo)
    halo.addColorStop(0, cian(alfaHalo * 1.5))
    halo.addColorStop(0.35, cian(alfaHalo * 0.55))
    halo.addColorStop(1, cian(0))
    contexto.fillStyle = halo
    contexto.fillRect(centroX - radioHalo, centroY - radioHalo, radioHalo * 2, radioHalo * 2)

    // Esfera: proyección con rotación en Y, inclinación fija y deformación por ruido
    const radioBase = radioEsfera * (1 + respiro * 0.045 + actual.hinchazon * amplitud + golpe * 0.03)
    const cosenoGiro = Math.cos(rotacionY)
    const senoGiro = Math.sin(rotacionY)
    const cosenoInclinacion = Math.cos(INCLINACION)
    const senoInclinacion = Math.sin(INCLINACION)
    const proyectar = (puntoX, puntoY, puntoZ) => {
      const factorDeformacion = 1 + actual.deformacion * amplitud * 0.32 * ruido(puntoX, puntoY, puntoZ, segundos * 3) + actual.deformacion * 0.03 * ruido(puntoX * 2, puntoY * 2, puntoZ * 2, segundos)
      const radioDeformado = radioBase * factorDeformacion
      const rotadoX = puntoX * cosenoGiro + puntoZ * senoGiro
      let rotadoZ = -puntoX * senoGiro + puntoZ * cosenoGiro
      const rotadoY = puntoY * cosenoInclinacion - rotadoZ * senoInclinacion
      rotadoZ = puntoY * senoInclinacion + rotadoZ * cosenoInclinacion
      return [centroX + rotadoX * radioDeformado, centroY + rotadoY * radioDeformado, rotadoZ]
    }

    // Malla: 7 paralelos y 10 meridianos
    contexto.globalAlpha = encendiendo ? limitar((progreso - 0.55) / 0.25) : 1
    if (contexto.globalAlpha > 0) {
      contexto.strokeStyle = cian(0.09 * intensidad)
      contexto.beginPath()
      for (let paralelo = -3; paralelo <= 3; paralelo++) {
        const altura = paralelo / 4
        const radioParalelo = Math.sqrt(1 - altura * altura)
        for (let paso = 0; paso <= 40; paso++) {
          const angulo = (paso / 40) * TAU
          const punto = proyectar(Math.cos(angulo) * radioParalelo, altura, Math.sin(angulo) * radioParalelo)
          if (paso) contexto.lineTo(punto[0], punto[1])
          else contexto.moveTo(punto[0], punto[1])
        }
      }
      for (let meridiano = 0; meridiano < 10; meridiano++) {
        const anguloMeridiano = (meridiano / 10) * Math.PI
        for (let paso = 0; paso <= 40; paso++) {
          const angulo = (paso / 40) * TAU
          const punto = proyectar(Math.cos(anguloMeridiano) * Math.sin(angulo), Math.cos(angulo), Math.sin(anguloMeridiano) * Math.sin(angulo))
          if (paso) contexto.lineTo(punto[0], punto[1])
          else contexto.moveTo(punto[0], punto[1])
        }
      }
      contexto.stroke()
    }

    // Partículas en 4 niveles de profundidad (espiral desde los bordes durante la ignición)
    const convergencia = encendiendo ? salidaCubica(limitar((progreso - 0.08) / 0.55)) : 1
    contexto.globalAlpha = encendiendo ? limitar((progreso - 0.06) * 6) : 1
    const niveles = [[], [], [], []]
    for (let indice = 0; indice < PARTICULAS; indice++) {
      const punto = proyectar(puntos[indice][0], puntos[indice][1], puntos[indice][2])
      if (convergencia < 1) {
        const [anguloInicial, distancia] = origenes[indice]
        const angulo = anguloInicial + (1 - convergencia) * 1.6
        const distanciaInicial = ladoMenor * distancia
        punto[0] = centroX + Math.cos(angulo) * distanciaInicial * (1 - convergencia) + (punto[0] - centroX) * convergencia
        punto[1] = centroY + Math.sin(angulo) * distanciaInicial * (1 - convergencia) + (punto[1] - centroY) * convergencia
      }
      niveles[Math.min(3, Math.floor((punto[2] + 1) * 2))].push(punto)
    }
    niveles.forEach((grupo, profundidad) => {
      contexto.fillStyle = profundidad === 3 ? brillante(0.85 * intensidad) : cian((0.18 + profundidad * 0.22) * intensidad)
      const lado = 0.8 + profundidad * 0.5
      contexto.beginPath()
      grupo.forEach((punto) => contexto.rect(punto[0] - lado / 2, punto[1] - lado / 2, lado, lado))
      contexto.fill()
    })
    contexto.globalAlpha = 1
    const centro = contexto.createRadialGradient(centroX, centroY, 0, centroX, centroY, radioBase * 0.6)
    centro.addColorStop(0, brillante((0.35 * intensidad + amplitud * 0.2) * (encendiendo ? limitar(progreso / 0.3) : 1)))
    centro.addColorStop(1, brillante(0))
    contexto.fillStyle = centro
    contexto.beginPath()
    contexto.arc(centroX, centroY, radioBase * 0.6, 0, TAU)
    contexto.fill()

    // Anillos (se trazan durante la ignición)
    const radioAnilloInterior = radioEsfera * 1.42
    const radioAnilloMedio = radioEsfera * 1.6
    const radioAnilloExterior = radioEsfera * 1.8
    const trazoAnilloInterior = encendiendo ? limitar((progreso - 0.45) / 0.25) : 1
    const trazoAnilloMedio = encendiendo ? limitar((progreso - 0.55) / 0.25) : 1
    const trazoAnilloExterior = encendiendo ? limitar((progreso - 0.65) / 0.25) : 1
    cuna(trazoAnilloInterior, anillo[0], radioAnilloInterior, () => {
      contexto.lineWidth = 1
      contexto.strokeStyle = cian(0.5 * intensidad)
      contexto.beginPath()
      contexto.arc(centroX, centroY, radioAnilloInterior, 0, TAU)
      contexto.stroke()
      contexto.beginPath()
      for (let marca = 0; marca < 72; marca++) {
        const angulo = anillo[0] + (marca / 72) * TAU
        const largo = marca % 6 === 0 ? 9 : 4
        contexto.moveTo(centroX + Math.cos(angulo) * radioAnilloInterior, centroY + Math.sin(angulo) * radioAnilloInterior)
        contexto.lineTo(centroX + Math.cos(angulo) * (radioAnilloInterior + largo), centroY + Math.sin(angulo) * (radioAnilloInterior + largo))
      }
      contexto.stroke()
    })
    cuna(trazoAnilloMedio, -anillo[1], radioAnilloMedio, () => {
      contexto.lineWidth = 2.5
      contexto.strokeStyle = cian(0.7 * intensidad)
      for (let arco = 0; arco < 4; arco++) {
        const angulo = anillo[1] + (arco * Math.PI) / 2
        contexto.beginPath()
        contexto.arc(centroX, centroY, radioAnilloMedio, angulo, angulo + Math.PI / 2 - 0.35)
        contexto.stroke()
      }
      contexto.lineWidth = 1
      contexto.strokeStyle = cian(0.22 * intensidad)
      contexto.beginPath()
      contexto.arc(centroX, centroY, radioAnilloMedio + 5, 0, TAU)
      contexto.stroke()
    })
    cuna(trazoAnilloExterior, anillo[2], radioAnilloExterior, () => {
      contexto.lineWidth = 1
      contexto.setLineDash([2, 6])
      contexto.lineDashOffset = -anillo[2] * radioAnilloExterior
      contexto.strokeStyle = cian(0.45 * intensidad)
      contexto.beginPath()
      contexto.arc(centroX, centroY, radioAnilloExterior, 0, TAU)
      contexto.stroke()
      contexto.setLineDash([])
      contexto.fillStyle = brillante(0.85 * intensidad)
      for (let flecha = 0; flecha < 3; flecha++) {
        const angulo = anillo[2] + (flecha * TAU) / 3
        contexto.save()
        contexto.translate(centroX + Math.cos(angulo) * radioAnilloExterior, centroY + Math.sin(angulo) * radioAnilloExterior)
        contexto.rotate(angulo)
        contexto.beginPath()
        contexto.moveTo(-5, -4)
        contexto.lineTo(3, 0)
        contexto.lineTo(-5, 4)
        contexto.closePath()
        contexto.fill()
        contexto.restore()
      }
    })

    // Ecualizador radial
    const radioEcualizador = radioEsfera * 1.98
    const largoMaximo = radioEsfera * 0.9
    for (let barra = 0; barra < BARRAS; barra++) {
      const angulo = (barra / BARRAS) * TAU
      const ruidoBarra = Math.abs(ruido(Math.cos(angulo) * 1.5, Math.sin(angulo) * 1.5, 0.3, segundos * 4))
      const objetivo =
        actual.gananciaBarras * amplitud * (0.3 + 0.7 * ruidoBarra) +
        0.04 +
        0.03 * (respiro + 1) * actual.respiracion * (0.5 + 0.5 * Math.sin(angulo * 3 + segundos)) +
        golpe * (0.35 + 0.65 * ruidoBarra) * 0.9
      barras[barra] += (objetivo - barras[barra]) * Math.min(1, deltaSegundos * (golpe > barras[barra] ? 30 : 14))
    }
    contexto.globalAlpha = encendiendo ? limitar((progreso - 0.72) / 0.15) : 1
    if (contexto.globalAlpha > 0) {
      contexto.lineWidth = Math.max(1.5, ladoMenor * 0.005)
      contexto.strokeStyle = cian(0.7 * intensidad)
      contexto.beginPath()
      for (let barra = 0; barra < BARRAS; barra++) {
        const angulo = (barra / BARRAS) * TAU - Math.PI / 2
        const largo = 3 + barras[barra] * largoMaximo
        contexto.moveTo(centroX + Math.cos(angulo) * radioEcualizador, centroY + Math.sin(angulo) * radioEcualizador)
        contexto.lineTo(centroX + Math.cos(angulo) * (radioEcualizador + largo), centroY + Math.sin(angulo) * (radioEcualizador + largo))
      }
      contexto.stroke()
      contexto.strokeStyle = brillante(0.7 * intensidad)
      contexto.beginPath()
      for (let barra = 0; barra < BARRAS; barra++) {
        if (barras[barra] < 0.45) continue
        const angulo = (barra / BARRAS) * TAU - Math.PI / 2
        const largo = 3 + barras[barra] * largoMaximo
        contexto.moveTo(centroX + Math.cos(angulo) * (radioEcualizador + largo * 0.6), centroY + Math.sin(angulo) * (radioEcualizador + largo * 0.6))
        contexto.lineTo(centroX + Math.cos(angulo) * (radioEcualizador + largo), centroY + Math.sin(angulo) * (radioEcualizador + largo))
      }
      contexto.stroke()
    }
    contexto.globalAlpha = 1

    // Órbitas con estela (pensando)
    if (actual.orbita > 0.01) {
      for (const orbita of orbitas) {
        orbita.fase += orbita.velocidad * deltaSegundos * (0.4 + actual.orbita * 1.6) * factorGiro
        for (let indiceEstela = 0; indiceEstela < 7; indiceEstela++) {
          const fase = orbita.fase - indiceEstela * 0.07 * Math.sign(orbita.velocidad)
          const desplazamientoX = Math.cos(fase) * radioEsfera * orbita.radio
          const desplazamientoY = Math.sin(fase) * radioEsfera * orbita.radio * orbita.achatamiento
          const puntoX = centroX + desplazamientoX * Math.cos(orbita.rotacion) - desplazamientoY * Math.sin(orbita.rotacion)
          const puntoY = centroY + desplazamientoX * Math.sin(orbita.rotacion) + desplazamientoY * Math.cos(orbita.rotacion)
          contexto.fillStyle = indiceEstela ? cian(actual.orbita * 0.5 * (1 - indiceEstela / 7)) : brillante(actual.orbita * 0.95)
          const lado = indiceEstela ? 1.4 : 2.2
          contexto.fillRect(puntoX - lado / 2, puntoY - lado / 2, lado, lado)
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

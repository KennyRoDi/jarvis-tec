// Animación de la secuencia de arranque (SPEC §3), sin React: en cada requestAnimationFrame aplica al DOM los
// valores de utilidades/lineaTiempo.js y escribe el progreso que lee el motor del núcleo.
//
// montarAnimacion(opciones) → detener()
//   capas        elementos del overlay { sombra, reticula, linea, brillo, barrido, registro, carga,
//                cargaNumero, cargaBarra, omitir }
//   lienzo       el lienzo de 1280×800 (contiene [data-despliegue] y [data-centro-nucleo])
//   intro        { leerBeat(), volumen(v) } de audio/intro.js
//   lineas()     líneas actuales del registro (utilidades/registroArranque.js)
//   clases       clases CSS de las líneas del registro { linea, prefijo, estado, cursor }
//   alSaludar    se llama una vez a los 18 s
//   alTerminar   se llama una vez a los 20.2 s

import { escribirArranque } from '../../estado/arranque'
import {
  beatSimulado,
  capas as valoresCapas,
  caracteresVisibles,
  cursorVisible,
  despliegue,
  envolventeBeat,
  linea as valoresLinea,
  MOMENTOS,
} from '../../utilidades/lineaTiempo'

const ANCHO_LIENZO = 1280
const DISTANCIA_CARGA = 238 // px bajo el centro del núcleo, como en el diseño

/** Centro del núcleo en px del lienzo (sin la escala de la ventana). */
function medirCentro(lienzo) {
  const caja = lienzo.getBoundingClientRect()
  const escala = caja.width / ANCHO_LIENZO || 1
  const nucleo = lienzo.querySelector('[data-centro-nucleo]')?.getBoundingClientRect()
  if (!nucleo) return { x: ANCHO_LIENZO / 2, y: lienzo.offsetHeight / 2, escala, caja }
  return {
    x: (nucleo.left + nucleo.width / 2 - caja.left) / escala,
    y: (nucleo.top + nucleo.height / 2 - caja.top) / escala,
    escala,
    caja,
  }
}

const paneles = (lienzo) =>
  [...lienzo.querySelectorAll('[data-despliegue]')].sort((a, b) => Number(a.dataset.despliegue) - Number(b.dataset.despliegue))

function limpiarPanel(elemento) {
  elemento.style.opacity = ''
  elemento.style.transform = ''
  elemento.style.filter = ''
}

export function montarAnimacion({ capas, lienzo, intro, lineas, clases, alSaludar, alTerminar }) {
  const movimientoReducido = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  const inicio = performance.now()
  const avisados = { saludo: false, fin: false }
  const centro = medirCentro(lienzo)
  const elementos = paneles(lienzo)
  let desplazamientos = null
  let cuadro

  elementos.forEach((el) => {
    el.style.opacity = '0'
  })
  capas.brillo.style.background = `radial-gradient(circle at ${centro.x}px ${centro.y}px, rgba(46,230,255,.55), transparent 55%)`
  capas.carga.style.left = `${centro.x}px`
  capas.carga.style.top = `${centro.y + DISTANCIA_CARGA}px`

  // Registro: un nodo por línea; solo se toca el DOM cuando cambia el texto.
  const nodos = []
  const textos = new Map()
  const fijarTexto = (nodo, texto) => {
    if (textos.get(nodo) !== texto) {
      nodo.textContent = texto
      textos.set(nodo, texto)
    }
  }
  function nodoLinea(i) {
    if (!nodos[i]) {
      const fila = document.createElement('div')
      fila.className = clases.linea
      const prefijo = document.createElement('span')
      prefijo.className = clases.prefijo
      const estado = document.createElement('span')
      estado.className = clases.estado
      const cursor = document.createElement('span')
      cursor.className = clases.cursor
      cursor.textContent = '_'
      fila.append(prefijo, estado, cursor)
      capas.registro.append(fila)
      nodos[i] = { fila, prefijo, estado, cursor }
    }
    return nodos[i]
  }

  function dibujarRegistro(t, tiempoReal) {
    const actuales = lineas()
    const cursor = cursorVisible(tiempoReal)
    let tecleando = false
    actuales.forEach((datos, i) => {
      const nodo = nodoLinea(i)
      const completo = datos.prefijo + datos.estado
      const visibles = caracteresVisibles(t, i, completo.length)
      nodo.fila.hidden = visibles < 0
      if (visibles < 0) return
      const escribiendo = visibles < completo.length || datos.pendiente
      if (escribiendo) tecleando = true
      fijarTexto(nodo.prefijo, datos.prefijo.slice(0, visibles))
      fijarTexto(nodo.estado, completo.slice(datos.prefijo.length, Math.max(datos.prefijo.length, visibles)))
      nodo.fila.dataset.aviso = String(datos.aviso)
      nodo.cursor.hidden = !(escribiendo && cursor)
    })
    // Línea de espera «> _» cuando terminó de teclear todo
    const espera = nodoLinea(actuales.length)
    espera.fila.hidden = tecleando || t < MOMENTOS.INICIO_REGISTRO
    fijarTexto(espera.prefijo, '> ')
    fijarTexto(espera.estado, '')
    espera.cursor.hidden = !cursor
    for (let i = actuales.length + 1; i < nodos.length; i++) nodos[i].fila.hidden = true
  }

  function desplegar(t) {
    if (t < MOMENTOS.INICIO_DESPLIEGUE) return
    if (!desplazamientos) {
      const { x, y, escala, caja } = medirCentro(lienzo)
      desplazamientos = elementos.map((el) => {
        const r = el.getBoundingClientRect()
        return {
          dx: x - (r.left + r.width / 2 - caja.left) / escala,
          dy: y - (r.top + r.height / 2 - caja.top) / escala,
        }
      })
    }
    elementos.forEach((el, i) => {
      const v = despliegue(t, i, desplazamientos[i], movimientoReducido ? () => 0.5 : Math.random)
      if (v === null) return limpiarPanel(el)
      if (v.oculto) {
        el.style.opacity = '0'
        return undefined
      }
      el.style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.escala})`
      el.style.opacity = String(v.opacidad)
      el.style.filter = v.glitch && !movimientoReducido ? 'brightness(1.7) drop-shadow(0 0 6px rgba(46,230,255,.8))' : ''
      return undefined
    })
  }

  function cuadroAnimacion(ahora) {
    cuadro = requestAnimationFrame(cuadroAnimacion)
    const t = (ahora - inicio) / 1000
    const c = valoresCapas(t)
    const l = valoresLinea(t)

    capas.linea.style.transform = `scaleX(${l.escala})`
    capas.linea.style.opacity = String(l.opacidad)
    capas.reticula.style.clipPath = `circle(${c.radioReticula}px at ${centro.x}px ${centro.y}px)`
    capas.reticula.style.opacity = String(c.opacidadReticula)
    capas.sombra.style.opacity = String(c.opacidadSombra)
    capas.barrido.style.opacity = String(c.opacidadBarrido)
    capas.registro.style.opacity = String(c.opacidadRegistro)
    capas.carga.style.opacity = String(c.opacidadCarga)
    capas.cargaNumero.textContent = `${Math.round(c.progreso * 100)}%`
    capas.cargaBarra.style.width = `${c.progreso * 100}%`
    capas.omitir.style.opacity = String(c.opacidadOmitir)
    capas.omitir.style.pointerEvents = c.opacidadOmitir > 0 ? 'auto' : 'none'

    const beat = (intro.leerBeat() ?? beatSimulado(t)) * envolventeBeat(t)
    intro.volumen(c.volumen)
    capas.brillo.style.opacity = String(beat * 0.22)
    escribirArranque({ activo: true, progreso: c.progreso, beat, barras: c.barras })

    dibujarRegistro(t, t)
    desplegar(t)

    if (t >= MOMENTOS.SALUDO && !avisados.saludo) {
      avisados.saludo = true
      alSaludar()
    }
    if (t >= MOMENTOS.FIN && !avisados.fin) {
      avisados.fin = true
      alTerminar()
    }
  }

  cuadro = requestAnimationFrame(cuadroAnimacion)

  return function detener() {
    cancelAnimationFrame(cuadro)
    elementos.forEach(limpiarPanel)
    nodos.forEach((n) => n.fila.remove())
    escribirArranque(null)
  }
}

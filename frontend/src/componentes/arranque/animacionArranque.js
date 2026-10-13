// Animación de la secuencia de arranque (SPEC §3), sin React: en cada requestAnimationFrame aplica al DOM los
// valores de utilidades/lineaTiempo.js y escribe el progreso que lee el motor del núcleo.
//
// montarAnimacion(opciones) → detener()
//   capas        elementos del overlay { sombra, reticula, linea, brillo, barrido, registro, carga,
//                cargaNumero, cargaBarra, omitir }
//   lienzo       la pantalla (contiene [data-despliegue] y [data-centro-nucleo])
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

// La carga va bajo el núcleo, en su anillo exterior: 238 px con el núcleo de 512 px del diseño.
const DISTANCIA_CARGA = 0.465
const MARGEN_CARGA = 16 // px libres bajo la carga (ventana baja) y a su derecha (ventana angosta)
const SEPARACION_REGISTRO = 24 // px entre el registro y la carga

/** Centro y lado (el núcleo es cuadrado: el menor de ancho y alto) del núcleo medido, en px de la pantalla. */
function medirCentro(lienzo) {
  const caja = lienzo.getBoundingClientRect()
  const nucleo = lienzo.querySelector('[data-centro-nucleo]')?.getBoundingClientRect()
  if (!nucleo) return { x: caja.width / 2, y: caja.height / 2, lado: Math.min(caja.width, caja.height), caja }
  return {
    x: nucleo.left + nucleo.width / 2 - caja.left,
    y: nucleo.top + nucleo.height / 2 - caja.top,
    lado: Math.min(nucleo.width, nucleo.height),
    caja,
  }
}

const paneles = (lienzo) =>
  [...lienzo.querySelectorAll('[data-despliegue]')].sort((primero, segundo) => Number(primero.dataset.despliegue) - Number(segundo.dataset.despliegue))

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

  elementos.forEach((elemento) => {
    elemento.style.opacity = '0'
  })
  capas.brillo.style.background = `radial-gradient(circle at ${centro.x}px ${centro.y}px, rgba(46,230,255,.55), transparent 55%)`
  capas.linea.style.top = `${centro.y - 1}px`
  // En ventanas angostas el registro (abajo a la izquierda) llega hasta el núcleo: la carga se corre a la
  // derecha lo justo para no taparlo. El registro es monoespaciado: su ancho sale del número de caracteres.
  const anchoCarga = capas.carga.offsetWidth
  const sonda = document.createElement('span')
  sonda.textContent = '0'.repeat(20)
  capas.registro.append(sonda)
  const anchoCaracter = sonda.offsetWidth / 20
  sonda.remove()
  let caracteresRegistro = -1
  function colocarCarga(caracteres) {
    if (caracteres === caracteresRegistro) return
    caracteresRegistro = caracteres
    const finRegistro = capas.registro.offsetLeft + caracteres * anchoCaracter + SEPARACION_REGISTRO
    const izquierda = Math.max(centro.x, finRegistro + anchoCarga / 2)
    capas.carga.style.left = `${Math.min(izquierda, centro.caja.width - anchoCarga / 2 - MARGEN_CARGA)}px`
  }
  colocarCarga(0)
  const maximoCarga = centro.caja.height - capas.carga.offsetHeight - MARGEN_CARGA
  capas.carga.style.top = `${Math.min(centro.y + centro.lado * DISTANCIA_CARGA, maximoCarga)}px`

  // Registro: un nodo por línea; solo se toca el DOM cuando cambia el texto.
  const nodos = []
  const textos = new Map()
  const fijarTexto = (nodo, texto) => {
    if (textos.get(nodo) !== texto) {
      nodo.textContent = texto
      textos.set(nodo, texto)
    }
  }
  function nodoLinea(indice) {
    if (!nodos[indice]) {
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
      nodos[indice] = { fila, prefijo, estado, cursor }
    }
    return nodos[indice]
  }

  function dibujarRegistro(segundos, tiempoReal) {
    const actuales = lineas()
    colocarCarga(Math.max(0, ...actuales.map((lineaActual) => lineaActual.prefijo.length + lineaActual.estado.length + 1)))
    const cursor = cursorVisible(tiempoReal)
    let tecleando = false
    actuales.forEach((datos, indice) => {
      const nodo = nodoLinea(indice)
      const completo = datos.prefijo + datos.estado
      const visibles = caracteresVisibles(segundos, indice, completo.length)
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
    espera.fila.hidden = tecleando || segundos < MOMENTOS.INICIO_REGISTRO
    fijarTexto(espera.prefijo, '> ')
    fijarTexto(espera.estado, '')
    espera.cursor.hidden = !cursor
    for (let indice = actuales.length + 1; indice < nodos.length; indice++) nodos[indice].fila.hidden = true
  }

  function desplegar(segundos) {
    if (segundos < MOMENTOS.INICIO_DESPLIEGUE) return
    if (!desplazamientos) {
      const { centroX, centroY, caja } = medirCentro(lienzo)
      desplazamientos = elementos.map((elemento) => {
        const rectangulo = elemento.getBoundingClientRect()
        return {
          desplazamientoX: centroX - (rectangulo.left + rectangulo.width / 2 - caja.left),
          desplazamientoY: centroY - (rectangulo.top + rectangulo.height / 2 - caja.top),
        }
      })
    }
    elementos.forEach((elemento, indice) => {
      const estadoPanel = despliegue(segundos, indice, desplazamientos[indice], movimientoReducido ? () => 0.5 : Math.random)
      if (estadoPanel === null) return limpiarPanel(elemento)
      if (estadoPanel.oculto) {
        elemento.style.opacity = '0'
        return undefined
      }
      elemento.style.transform = `translate(${estadoPanel.x}px, ${estadoPanel.y}px) scale(${estadoPanel.escala})`
      elemento.style.opacity = String(estadoPanel.opacidad)
      elemento.style.filter = estadoPanel.glitch && !movimientoReducido ? 'brightness(1.7) drop-shadow(0 0 6px rgba(46,230,255,.8))' : ''
      return undefined
    })
  }

  function cuadroAnimacion(ahora) {
    cuadro = requestAnimationFrame(cuadroAnimacion)
    const segundos = (ahora - inicio) / 1000
    const capasActuales = valoresCapas(segundos)
    const lineaActual = valoresLinea(segundos)

    capas.linea.style.transform = `scaleX(${lineaActual.escala})`
    capas.linea.style.opacity = String(lineaActual.opacidad)
    capas.reticula.style.clipPath = `circle(${capasActuales.radioReticula}px at ${centro.x}px ${centro.y}px)`
    capas.reticula.style.opacity = String(capasActuales.opacidadReticula)
    capas.sombra.style.opacity = String(capasActuales.opacidadSombra)
    capas.barrido.style.opacity = String(capasActuales.opacidadBarrido)
    capas.registro.style.opacity = String(capasActuales.opacidadRegistro)
    capas.carga.style.opacity = String(capasActuales.opacidadCarga)
    capas.cargaNumero.textContent = `${Math.round(capasActuales.progreso * 100)}%`
    capas.cargaBarra.style.width = `${capasActuales.progreso * 100}%`
    capas.omitir.style.opacity = String(capasActuales.opacidadOmitir)
    capas.omitir.style.pointerEvents = capasActuales.opacidadOmitir > 0 ? 'auto' : 'none'

    const beat = (intro.leerBeat() ?? beatSimulado(segundos)) * envolventeBeat(segundos)
    intro.volumen(capasActuales.volumen)
    capas.brillo.style.opacity = String(beat * 0.22)
    escribirArranque({ activo: true, progreso: capasActuales.progreso, beat, barras: capasActuales.barras })

    dibujarRegistro(segundos, segundos)
    desplegar(segundos)

    if (segundos >= MOMENTOS.SALUDO && !avisados.saludo) {
      avisados.saludo = true
      alSaludar()
    }
    if (segundos >= MOMENTOS.FIN && !avisados.fin) {
      avisados.fin = true
      alTerminar()
    }
  }

  cuadro = requestAnimationFrame(cuadroAnimacion)

  return function detener() {
    cancelAnimationFrame(cuadro)
    elementos.forEach(limpiarPanel)
    nodos.forEach((nodo) => nodo.fila.remove())
    escribirArranque(null)
  }
}

// Secuencia de arranque (SPEC §3). React decide la fase: pantalla de encendido (núcleo apagado), overlay
// corriendo (20.2 s) u oculto. La animación por cuadro vive en animacionArranque.js.

import { useEffect, useRef, useState } from 'react'
import { activarContexto } from '../../audio/contexto'
import { reproducirIntro } from '../../audio/intro'
import { ESTADOS, EVENTOS } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import { comprobarSistemas } from '../../flujos/comprobacionesArranque'
import { decir } from '../../flujos/respuestas'
import { lineasRegistro, saludoArranque } from '../../utilidades/registroArranque'
import { marcarIntroVista } from '../../utilidades/sesion'
import { montarAnimacion } from './animacionArranque'
import { BotonEncendido } from './BotonEncendido'
import { CargaNucleo } from './CargaNucleo'
import { RegistroArranque } from './RegistroArranque'
import ESTILOS_REGISTRO from './RegistroArranque.module.css'
import ESTILOS from './SecuenciaArranque.module.css'

const CLASES_REGISTRO = {
  linea: ESTILOS_REGISTRO.linea,
  prefijo: ESTILOS_REGISTRO.prefijo,
  estado: ESTILOS_REGISTRO.estado,
  cursor: ESTILOS_REGISTRO.cursor,
}

export function SecuenciaArranque() {
  const apagado = useStore((estado) => estado.nucleo === ESTADOS.APAGADO)
  const [corriendo, setCorriendo] = useState(false)

  async function encender() {
    await activarContexto()
    useStore.getState().despachar(EVENTOS.ENCENDER)
    setCorriendo(true)
  }

  function terminar() {
    marcarIntroVista()
    setCorriendo(false)
  }

  if (corriendo) return <Overlay alTerminar={terminar} />
  if (apagado) return <BotonEncendido alEncender={encender} />
  return null
}

function Overlay({ alTerminar }) {
  const contenedor = useRef(null)
  const sombra = useRef(null)
  const reticula = useRef(null)
  const linea = useRef(null)
  const brillo = useRef(null)
  const barrido = useRef(null)
  const registro = useRef(null)
  const carga = useRef(null)
  const cargaNumero = useRef(null)
  const cargaBarra = useRef(null)
  const botonOmitir = useRef(null)
  const terminarRef = useRef(alTerminar)

  useEffect(() => {
    terminarRef.current = alTerminar
  }, [alTerminar])

  // Omitir: si aún arranca, pasa a reposo; si ya saluda, el saludo sigue y solo se quita el overlay.
  const omitir = () => {
    useStore.getState().despachar(EVENTOS.OMITIR)
    terminarRef.current()
  }

  useEffect(() => {
    let vigente = true
    const resultados = {}
    comprobarSistemas((clave, valor) => {
      if (vigente) resultados[clave] = valor
    })

    const intro = reproducirIntro()
    const detenerAnimacion = montarAnimacion({
      capas: {
        sombra: sombra.current,
        reticula: reticula.current,
        linea: linea.current,
        brillo: brillo.current,
        barrido: barrido.current,
        registro: registro.current,
        carga: carga.current,
        cargaNumero: cargaNumero.current,
        cargaBarra: cargaBarra.current,
        omitir: botonOmitir.current,
      },
      lienzo: contenedor.current.parentElement,
      intro,
      lineas: () => lineasRegistro(resultados),
      clases: CLASES_REGISTRO,
      alSaludar: () => {
        const turno = useStore.getState().nuevoTurno()
        decir(turno, saludoArranque(resultados), EVENTOS.SALUDAR)
      },
      alTerminar: () => terminarRef.current(),
    })

    const alTeclear = (evento) => {
      if (evento.key !== 'Escape') return
      useStore.getState().despachar(EVENTOS.OMITIR)
      terminarRef.current()
    }
    window.addEventListener('keydown', alTeclear)

    return () => {
      vigente = false
      window.removeEventListener('keydown', alTeclear)
      detenerAnimacion()
      intro.detener()
    }
  }, [])

  return (
    <div ref={contenedor} className={ESTILOS.overlay}>
      <div ref={sombra} className={ESTILOS.sombra} />
      <div ref={reticula} className={ESTILOS.reticula} />
      <div ref={linea} className={ESTILOS.linea} />
      <div ref={brillo} className={ESTILOS.brillo} />
      <div ref={barrido} className={ESTILOS.barrido} />
      <RegistroArranque ref={registro} />
      <CargaNucleo ref={carga} refNumero={cargaNumero} refBarra={cargaBarra} />
      <button ref={botonOmitir} type="button" className={ESTILOS.omitir} onClick={omitir}>
        OMITIR (Esc)
      </button>
    </div>
  )
}

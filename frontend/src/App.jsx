// Pantalla principal de JarvisTEC: las 7 zonas del HUD en una rejilla fluida a pantalla completa y la secuencia de arranque.
// Etapa 2: pestañas de modo (paneles/modos.js); los modos nuevos reemplazan la zona central por su panel.

import { createElement, useEffect } from 'react'
import { SecuenciaArranque } from './componentes/arranque/SecuenciaArranque'
import { BarraSuperior } from './componentes/barra-superior/BarraSuperior'
import { PanelCamara } from './componentes/camara/PanelCamara'
import { BarraComando } from './componentes/comando/BarraComando'
import { FormularioModelo } from './componentes/formulario/FormularioModelo'
import { Lienzo } from './componentes/Lienzo'
import { PanelModelos } from './componentes/modelos/PanelModelos'
import { ZonaNucleo } from './componentes/nucleo/ZonaNucleo'
import { PanelRespuesta } from './componentes/respuesta/PanelRespuesta'
import { EVENTOS } from './estado/maquinaNucleo'
import { useStore } from './estado/store'
import { useModelos } from './hooks/useModelos'
import { useParametrosDesarrollo } from './hooks/useParametrosDesarrollo'
import { useSalud } from './hooks/useSalud'
import { PANELES } from './paneles'
import { SelectorModo } from './paneles/SelectorModo'
import { leerParametrosDesarrollo } from './utilidades/desarrollo'
import { saltarIntroAlCargar } from './utilidades/sesion'
import ESTILOS from './App.module.css'

// Se decide una sola vez al cargar (SPEC §3): VITE_SALTAR_INTRO, intro ya vista en la sesión o ?boot=off.
const SALTAR_INTRO = saltarIntroAlCargar({
  saltarPorEntorno: import.meta.env.VITE_SALTAR_INTRO === 'true',
  sinArranqueDesarrollo: import.meta.env.DEV && leerParametrosDesarrollo(window.location.search).sinArranque,
})

export default function App() {
  useSalud()
  useModelos()
  useParametrosDesarrollo()
  const panelModo = useStore((estado) => PANELES[estado.modo] ?? null)

  useEffect(() => {
    if (SALTAR_INTRO) useStore.getState().despachar(EVENTOS.OMITIR)
  }, [])

  return (
    <Lienzo>
      <BarraSuperior />
      <div className={ESTILOS.centro}>
        <SelectorModo />
        {/* El HUD del asistente se oculta (no se desmonta) para no cortar la cámara ni el análisis de emoción. */}
        <main className={ESTILOS.media} hidden={panelModo !== null}>
          <div className={ESTILOS.izquierda}>
            <PanelCamara />
            <PanelModelos />
          </div>
          <ZonaNucleo />
          <div className={ESTILOS.derecha}>
            <FormularioModelo />
            <PanelRespuesta />
          </div>
        </main>
        {panelModo && <main className={ESTILOS.modo}>{createElement(panelModo)}</main>}
      </div>
      <BarraComando />
      <SecuenciaArranque />
    </Lienzo>
  )
}

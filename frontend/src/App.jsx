// Pantalla principal de JarvisTEC: las 7 zonas del HUD sobre el lienzo de 1280×800.

import { useEffect } from 'react'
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
import estilos from './App.module.css'

export default function App() {
  useSalud()
  useModelos()
  useParametrosDesarrollo()

  // Sin secuencia de arranque todavía: se pasa directo a reposo.
  useEffect(() => useStore.getState().despachar(EVENTOS.OMITIR), [])

  return (
    <Lienzo>
      <BarraSuperior />
      <main className={estilos.media}>
        <div className={estilos.izquierda}>
          <PanelCamara />
          <PanelModelos />
        </div>
        <ZonaNucleo />
        <div className={estilos.derecha}>
          <FormularioModelo />
          <PanelRespuesta />
        </div>
      </main>
      <BarraComando />
    </Lienzo>
  )
}

// Formulario del modelo seleccionado, generado solo desde `esquema_entrada` y prellenado con
// `entrada_ejemplo` (SPEC §5). Ningún formulario se escribe a mano.

import { useMemo } from 'react'
import { aceptaEntrada, ESTADOS } from '../../estado/maquinaNucleo'
import { useStore } from '../../estado/store'
import { ejecutarModelo } from '../../flujos/ejecutarModelo'
import { useInfoModelo } from '../../hooks/useInfoModelo'
import { camposDesdeEsquema } from '../../utilidades/esquema'
import { etiquetaTipo, numeroModelo } from '../../utilidades/formato'
import { Panel } from '../comunes/Panel'
import { CampoFormulario } from './CampoFormulario'
import estilos from './FormularioModelo.module.css'

const SIN_FORMULARIO = { valores: {}, errores: {} }

export function FormularioModelo() {
  const modelo = useStore((s) => s.modelos.find((m) => m.slug === s.slugSeleccionado) ?? null)
  const info = useInfoModelo(modelo?.slug)
  const campos = useMemo(() => camposDesdeEsquema(info.datos?.esquema_entrada), [info.datos])
  const meta = info.estado === 'listo' ? `ESQUEMA · ${campos.length} CAMPOS` : 'ESQUEMA · — CAMPOS'

  return (
    <Panel corte="b" titulo="FORMULARIO DEL MODELO" meta={meta} interiorClassName={estilos.interior} data-despliegue="6">
      {modelo ? (
        <Contenido modelo={modelo} info={info} campos={campos} />
      ) : (
        <p className={estilos.vacio}>Selecciona un modelo del panel.</p>
      )}
    </Panel>
  )
}

function Contenido({ modelo, info, campos }) {
  const formulario = useStore((s) => s.formularios[modelo.slug] ?? SIN_FORMULARIO)
  const setValorCampo = useStore((s) => s.setValorCampo)
  const ocupado = useStore((s) => !aceptaEntrada(s.nucleo))
  const pensando = useStore((s) => s.nucleo === ESTADOS.PENSANDO)
  const bloqueado = !modelo.entrenado
  const listo = info.estado === 'listo'

  function alEnviar(evento) {
    evento.preventDefault()
    ejecutarModelo(modelo.slug)
  }

  return (
    <form className={estilos.formulario} onSubmit={alEnviar} noValidate>
      <div className={estilos.encabezado}>
        <h3 className={estilos.nombre} title={modelo.nombre}>
          <span className={estilos.numero}>{numeroModelo(modelo.id)}</span> · {modelo.nombre}
        </h3>
        <span className={estilos.tipo}>{etiquetaTipo(modelo.tipo)}</span>
      </div>

      {bloqueado && (
        <div className={estilos.aviso} role="status">
          <strong className={estilos.avisoTitulo}>MODELO AÚN NO ENTRENADO</strong>
          <span className={estilos.avisoTexto}>Entrena «{modelo.nombre}» en el backend para habilitar el formulario.</span>
        </div>
      )}

      <fieldset className={estilos.campos} data-bloqueado={bloqueado} disabled={bloqueado}>
        {info.estado === 'cargando' && <p className={estilos.estado}>CARGANDO ESQUEMA…</p>}
        {info.estado === 'error' && (
          <p className={`${estilos.estado} ${estilos.estadoError}`}>No se pudo cargar el esquema: {info.error?.message}</p>
        )}
        {listo && !campos.length && <p className={estilos.estado}>Este modelo no necesita datos de entrada.</p>}
        {listo &&
          campos.map((campo) => (
            <CampoFormulario
              key={campo.nombre}
              campo={campo}
              valor={formulario.valores[campo.nombre]}
              error={formulario.errores[campo.nombre]}
              alCambiar={(valor) => setValorCampo(modelo.slug, campo.nombre, valor)}
            />
          ))}
      </fieldset>

      {bloqueado ? (
        <button type="button" className={`${estilos.boton} ${estilos.botonBloqueado}`} disabled>
          MODELO NO DISPONIBLE
        </button>
      ) : (
        <button type="submit" className={estilos.boton} disabled={!listo || ocupado}>
          {pensando ? 'PROCESANDO…' : 'EJECUTAR MODELO ▸'}
        </button>
      )}
    </form>
  )
}

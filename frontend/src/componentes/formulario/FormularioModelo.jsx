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
import ESTILOS from './FormularioModelo.module.css'

const SIN_FORMULARIO = { valores: {}, errores: {} }

export function FormularioModelo() {
  const modelo = useStore((estado) => estado.modelos.find((candidato) => candidato.slug === estado.slugSeleccionado) ?? null)
  const info = useInfoModelo(modelo?.slug)
  const campos = useMemo(() => camposDesdeEsquema(info.datos?.esquema_entrada), [info.datos])
  const meta = info.estado === 'listo' ? `${campos.length} CAMPOS` : '— CAMPOS'

  return (
    <Panel corte="b" titulo="FORMULARIO DEL MODELO" meta={meta} interiorClassName={ESTILOS.interior} data-despliegue="6">
      {modelo ? (
        <Contenido modelo={modelo} info={info} campos={campos} />
      ) : (
        <p className={ESTILOS.vacio}>Selecciona un modelo del panel.</p>
      )}
    </Panel>
  )
}

function Contenido({ modelo, info, campos }) {
  const formulario = useStore((estado) => estado.formularios[modelo.slug] ?? SIN_FORMULARIO)
  const setValorCampo = useStore((estado) => estado.setValorCampo)
  const ocupado = useStore((estado) => !aceptaEntrada(estado.nucleo))
  const pensando = useStore((estado) => estado.nucleo === ESTADOS.PENSANDO)
  const bloqueado = !modelo.entrenado
  const listo = info.estado === 'listo'

  function alEnviar(evento) {
    evento.preventDefault()
    ejecutarModelo(modelo.slug)
  }

  return (
    <form className={ESTILOS.formulario} onSubmit={alEnviar} noValidate>
      <div className={ESTILOS.encabezado}>
        <h3 className={ESTILOS.nombre} title={modelo.nombre}>
          <span className={ESTILOS.numero}>{numeroModelo(modelo.id)}</span> · {modelo.nombre}
        </h3>
        <span className={ESTILOS.tipo}>{etiquetaTipo(modelo.tipo)}</span>
      </div>

      {bloqueado && (
        <div className={ESTILOS.aviso} role="status">
          <strong className={ESTILOS.avisoTitulo}>MODELO AÚN NO ENTRENADO</strong>
          <span className={ESTILOS.avisoTexto}>Entrena «{modelo.nombre}» en el backend para habilitar el formulario.</span>
        </div>
      )}

      <fieldset className={ESTILOS.campos} data-bloqueado={bloqueado} disabled={bloqueado}>
        {info.estado === 'cargando' && <p className={ESTILOS.estado}>CARGANDO ESQUEMA…</p>}
        {info.estado === 'error' && (
          <p className={`${ESTILOS.estado} ${ESTILOS.estadoError}`}>No se pudo cargar el esquema: {info.error?.message}</p>
        )}
        {listo && !campos.length && <p className={ESTILOS.estado}>Este modelo no necesita datos de entrada.</p>}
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
        <button type="button" className={`${ESTILOS.boton} ${ESTILOS.botonBloqueado}`} disabled>
          MODELO NO DISPONIBLE
        </button>
      ) : (
        <button type="submit" className={ESTILOS.boton} disabled={!listo || ocupado}>
          {pensando ? 'PROCESANDO…' : 'EJECUTAR MODELO ▸'}
        </button>
      )}
    </form>
  )
}

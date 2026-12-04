# Guion de la presentación y de la demostración en vivo (A-09)

Presentación de **10 minutos** con las diapositivas de `diapositivas/diapositivas.tex` y una demostración en vivo de la
aplicación. Lo pide el enunciado (aplicación funcional con demostración en vivo; ver `specs/etapa2/alcance_etapa2_spec.md`).

- **Dev 1 (visión):** diapositivas de visión y la parte de cámara, imagen y video de la demo.
- **Dev 2 (voz e integración):** diapositivas de voz, la parte de audio y métricas de la demo y el plan B.
- El modelo de voz se entrenó con **un solo hablante** (`h01`): **en la demo habla Dev 2**. Con otra voz falla, y eso se dice
  en la presentación, no se esconde.

## 1. Preparación

### El día anterior, en el equipo de la demostración

- [ ] `git pull` en `main`, `pip install -r requirements.txt` y `cd frontend; npm install; npm run build; cd ..`.
- [ ] `python herramientas\descargar_modelos.py`: todo «al día» (voz y, cuando existan, los de visión).
- [ ] `backend\.env` con `PROVEEDOR_VOZ=propio` y `PROVEEDOR_VISION=propio`, y además las credenciales de Azure y Gemini
      completas: son el plan B.
- [ ] Probar los tres proveedores de cada servicio (los comandos de la §4) y que el plan B funcione **antes** de necesitarlo.
- [ ] Copiar a una carpeta `demo` del escritorio, fuera del repositorio, los audios de respaldo de la §3:
      `entrenamiento_voz\datos\crudos\024_h01.wav`, `064_h01.wav` y `084_h01.wav`. También una imagen y un video de prueba
      de visión que Dev 1 elija.
- [ ] `python herramientas\bench\medir_latencia.py` en este mismo equipo, para que las cifras del panel de Métricas y del paper sean de aquí.
- [x] Ensayo completo cronometrado (§5).

### 15 minutos antes

- [ ] Equipo conectado a la corriente, sin modo de ahorro de energía y con las notificaciones silenciadas.
- [ ] Cerrar Chrome y otras apps que usen la cámara o el micrófono.
- [ ] Abrir la app con `python backend\main.py` y **dejarla abierta**: el modelo de voz se precarga al arrancar (≈ 1 s) y así
      la primera transcripción no espera.
- [ ] Grabar una frase de prueba en el modo AUDIO y comprobar que el proveedor diga `propio`. Si el modelo no alcanzó
      a precargarse, la primera transcripción tarda unos 3 s y las siguientes, menos de 1 s: por eso se hace antes.
- [ ] Dejar la app en el modo ASISTENTE y una terminal de PowerShell abierta en la carpeta del proyecto, con el venv activo, para el plan B.

## 2. Guion cronometrado (10:00)

| Tiempo | Quién | Diapositiva o acción | Qué decir (idea, no texto leído) |
|---|---|---|---|
| 0:00–0:30 | Dev 1 | Portada | Quiénes somos y qué es JarvisTEC. |
| 0:30–1:30 | Dev 1 | «Del asistente con APIs…» y «Arquitectura» | En la Etapa 1 todo era nube. Ahora los modelos propios la reemplazan sin cambiar la app: el proveedor se elige con una variable. |
| 1:30–4:30 | Dev 1 | Las 6 diapositivas de visión | Datos y partición por persona, la cadena de preprocesamiento, las dos redes, los resultados por clase, los errores y la latencia. |
| 4:30–5:30 | Dev 2 | «Voz: reconocimiento con CTC» | 100 audios propios, CTC, XLS-R contra una red desde cero. CER 0.045 frente a 0.141. 0.71 s para 5 s de audio. Limitación: un solo hablante. |
| 5:30–8:30 | Ambos | «Demostración en vivo» (§3) | Lo que se ve en pantalla. Si algo falla, se aplica el plan B (§4) sin detenerse a depurar. |
| 8:30–9:30 | Dev 1 y Dev 2 | «Conclusiones y limitaciones» | Qué modelo se eligió y por qué. Pocas personas y un solo hablante. Expresiones posadas. |
| 9:30–10:00 | Dev 2 | Cierre | Agradecer y abrir preguntas. |

Si se va atrasado: recortar en visión las diapositivas de errores y de latencia (sus cifras salen igual en el panel de
Métricas de la demo), nunca la demo.

## 3. La demostración en vivo (3:00)

Se cambia de las diapositivas a la ventana de JarvisTEC, que ya está abierta.

| Tiempo | Quién | Modo | Acción | Qué debe verse |
|---|---|---|---|---|
| 0:00–0:30 | Dev 1 | ASISTENTE | Mirar a la cámara y cambiar de expresión. | La emoción detectada con el modelo propio. |
| 0:30–1:00 | Dev 1 | IMAGEN | Cargar la imagen de prueba. | Clase, confianza, modelo y milisegundos. |
| 1:00–1:30 | Dev 1 | VIDEO | Pestaña En vivo unos segundos. | La clase cuadro a cuadro y los FPS (≥ 5). |
| 1:30–2:15 | Dev 2 | AUDIO | Grabar **«quiero clasificar vino blanco»** y luego pulsar «enviar al asistente». | El texto, la latencia (< 1 s), el proveedor `propio` y la intención «vino». El asistente abre el modelo del vino. |
| 2:15–2:40 | Dev 2 | ASISTENTE | Con el micrófono, decir **«dime el porcentaje de grasa corporal»**. | El asistente abre el modelo de grasa corporal y responde. |
| 2:40–3:00 | Dev 2 | MÉTRICAS | Mostrar el panel. | La mediana y el p95 de lo que se acaba de hacer, junto al objetivo: voz < 5 s por audio corto, clasificar imagen < 200 ms (5 FPS en vivo). Los FPS del video se ven en el modo VIDEO. |

**Por qué estas frases:** son de **validación**, o sea frases que el modelo nunca oyó al entrenar, y las transcribe sin
errores (CER 0 en `entrenamiento_voz/resultados/xlsr/metricas.json`). Hay una tercera de reserva:
**«dame el precio de la acción de amazon»**, también con CER 0. Conviene decirlo en voz alta: «esta frase no estaba en el
entrenamiento». Una frase de entrenamiento saldría perfecta, pero no demostraría nada.

**Hablar como al grabar:** a la misma distancia del micrófono, ritmo normal, sin pausas largas, y empezar a hablar
después de pulsar grabar.

## 4. Plan B: si algo falla

Regla: **no depurar en vivo**. Si algo no responde en unos 10 s, se aplica la fila que corresponda y se sigue.

| Qué falla | Qué hacer |
|---|---|
| El micrófono no graba, o el modelo entiende otra cosa | En el modo AUDIO, **cargar** el audio de respaldo de la carpeta `demo` (`024_h01.wav` es «quiero clasificar vino blanco», `064_h01.wav` es «dime el porcentaje de grasa corporal», `084_h01.wav` es «dame el precio de la acción de amazon»). Se transcribe con el mismo modelo propio. |
| La voz propia responde error 503 (modelo no cargado) | Cerrar la app y abrirla con Azure Speech: `$env:PROVEEDOR_VOZ="azure"; python backend\main.py`. |
| La visión propia falla o no hay modelos de visión | Cerrar la app y abrirla con Azure Face + Gemini: `$env:PROVEEDOR_VISION="azure_gemini"; python backend\main.py`. |
| No hay internet y además falla lo propio | Datos fijos, sin modelos ni nube: `$env:PROVEEDOR_VOZ="mock"; $env:PROVEEDOR_VISION="mock"; python backend\main.py`. La voz responde siempre «jarvis precio del bitcoin para mañana», sin importar lo que se diga. Decirlo: «esto es el modo simulado». |
| La cámara no abre | Saltar a IMAGEN y VIDEO con los archivos de la carpeta `demo`. |
| La ventana no abre o se cuelga | Cerrar la terminal, volver a correr `python backend\main.py`. Mientras arranca (≈ 5 s), explicar la diapositiva de arquitectura. |

- Las variables de la terminal **ganan** a las de `backend\.env` (`load_dotenv` no las sobrescribe) y valen solo para esa
  terminal. Para volver a lo propio, cerrar la app y abrir una terminal nueva.
- Cada respuesta dice qué proveedor la dio (campo `proveedor`, visible en los paneles). Si se usa el plan B, decirlo; no
  presentar a Azure como si fuera el modelo propio.

## 5. Ensayo cronometrado

Llenar en cada ensayo. Pasa con un total de 10:00 o menos y la demo sin plan B, salvo que se esté ensayando el plan B a propósito.

| Fecha | Equipo | Total | Demo | ¿Plan B? | Qué ajustar |
|---|---|---|---|---|---|
| | | | | | |

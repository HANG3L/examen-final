"""HelpDesk AI — Enrutador Inteligente de Tickets (Streamlit Community Cloud).

Clasifica un ticket en texto libre (español), lo enruta a un departamento con su
prioridad y SLA, y genera una respuesta sugerida lista para enviar.
"""
import json
import re
import unicodedata
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="HelpDesk AI", page_icon="🎫", layout="wide")

HORA_HONDURAS = timezone(timedelta(hours=-6), "CST")  # Honduras: UTC-6, sin horario de verano
UMBRAL_CONFIANZA = 0.40  # por debajo de esto el ticket va a revisión manual

SLA_HORAS = {"Urgente": 1, "Alta": 4, "Media": 24, "Baja": 48}
COLOR_PRIORIDAD = {"Urgente": "🔴", "Alta": "🟠", "Media": "🟡", "Baja": "🟢"}

RESPUESTAS = {
    "Seguridad y Fraude": (
        "Hola {nombre},\n\nGracias por avisarnos de inmediato. Por tu seguridad hemos bloqueado "
        "preventivamente tu tarjeta y abrimos una investigación por posible fraude ({motivo}). "
        "Un especialista de Seguridad te contactará en menos de {sla} hora(s). No compartas tu PIN "
        "ni códigos de verificación con nadie.\n\nTicket: {ticket}\nEquipo de Seguridad y Fraude"
    ),
    "Cancelaciones": (
        "Hola {nombre},\n\nHemos recibido tu solicitud ({motivo}). Antes de procesarla, un asesor "
        "revisará que no tengas saldos o pagos pendientes y te confirmará los pasos finales en un "
        "plazo máximo de {sla} horas.\n\nTicket: {ticket}\nEquipo de Cancelaciones"
    ),
    "Facturación y Cargos": (
        "Hola {nombre},\n\nLamentamos el inconveniente con tu cobro ({motivo}). Ya estamos revisando "
        "el movimiento en tu estado de cuenta. Si el cargo no corresponde, el reembolso se reflejará "
        "en 3 a 5 días hábiles. Te daremos una respuesta en menos de {sla} horas.\n\n"
        "Ticket: {ticket}\nEquipo de Facturación"
    ),
    "Cuenta y Verificación": (
        "Hola {nombre},\n\nGracias por escribirnos ({motivo}). Para continuar, verifica que tus datos "
        "personales estén actualizados en la app y ten a mano un documento de identidad vigente. "
        "Un asesor te guiará en menos de {sla} horas.\n\nTicket: {ticket}\nEquipo de Cuentas"
    ),
    "Pagos y Transferencias": (
        "Hola {nombre},\n\nEstamos revisando tu operación ({motivo}). Las transferencias pueden tardar "
        "hasta 1 día hábil en reflejarse; si después de ese tiempo no la ves, la rastrearemos con el "
        "banco receptor. Te actualizaremos en menos de {sla} horas.\n\nTicket: {ticket}\n"
        "Equipo de Pagos y Transferencias"
    ),
    "Soporte de Tarjetas": (
        "Hola {nombre},\n\nGracias por contactarnos ({motivo}). Desde la sección 'Tarjetas' de la app "
        "puedes revisar el estado, activar, bloquear o pedir una reposición. Si el problema continúa, "
        "un técnico te atenderá en menos de {sla} horas.\n\nTicket: {ticket}\nSoporte de Tarjetas"
    ),
    "Revisión manual": (
        "Hola {nombre},\n\nHemos recibido tu mensaje y un agente lo revisará personalmente para "
        "dirigirlo al área correcta. Te responderemos en menos de {sla} horas.\n\nTicket: {ticket}\n"
        "Mesa de Ayuda"
    ),
}

EJEMPLOS = {
    "— Escribir mi propio ticket —": "",
    "Tarjeta robada": "Me robaron la cartera esta mañana y mi tarjeta estaba adentro, ¡ayúdenme a bloquearla!",
    "Cobro doble": "En mi estado de cuenta aparece el mismo pago dos veces, me cobraron doble por una compra.",
    "Transferencia no llega": "Le envié dinero a un amigo hace dos días y todavía no le ha llegado.",
    "Cerrar cuenta": "Ya no quiero usar este banco, ¿cómo cierro mi cuenta?",
    "Verificar identidad": "¿Por qué tengo que verificar mi identidad? La app me sigue pidiendo mi documento.",
    "Tarjeta no funciona": "Mi tarjeta no funciona en ninguna tienda, siempre la rechazan.",
}


# ---------------------------------------------------------------- modelo
@st.cache_resource(show_spinner="Cargando modelo de IA...")
def cargar_recursos():
    modelo = tf.keras.models.load_model("modelo.keras")
    with open("vocabulario.json", encoding="utf-8") as f:
        vocabulario = json.load(f)
    with open("config_modelo.json", encoding="utf-8") as f:
        config = json.load(f)
    palabra_a_id = {p: i for i, p in enumerate(vocabulario)}
    return modelo, palabra_a_id, config


def limpiar(texto):
    """Mismo preprocesamiento que en el notebook."""
    texto = unicodedata.normalize("NFKD", str(texto).lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def a_secuencias(textos, palabra_a_id, max_len):
    filas = []
    for t in textos:
        ids = [palabra_a_id.get(p, 1) for p in limpiar(t).split()][:max_len]
        filas.append(ids + [0] * (max_len - len(ids)))
    return np.array(filas, dtype="int64")


def clasificar(textos, modelo, palabra_a_id, config):
    probs = modelo.predict(a_secuencias(textos, palabra_a_id, config["max_len"]), verbose=0)
    resultados = []
    for p in probs:
        orden = np.argsort(p)[::-1]
        intencion = config["clases"][int(orden[0])]
        confianza = float(p[orden[0]])
        ruta = config["enrutamiento"][intencion]
        departamento, prioridad = ruta["departamento"], ruta["prioridad"]
        if confianza < UMBRAL_CONFIANZA:
            departamento, prioridad = "Revisión manual", "Media"
        resultados.append({
            "intencion": intencion,
            "confianza": confianza,
            "departamento": departamento,
            "prioridad": prioridad,
            "top3": [(config["clases"][int(i)], float(p[i])) for i in orden[:3]],
        })
    return resultados


def legible(intencion):
    """Nombre de la intención en español (traducido en el notebook)."""
    nombre = config.get("nombres_es", {}).get(intencion) or intencion.replace("_", " ").replace("?", "")
    return nombre.strip().rstrip(".").capitalize()


def respuesta_sugerida(r, nombre, ticket_id):
    return RESPUESTAS[r["departamento"]].format(
        nombre=nombre or "cliente",
        motivo=legible(r["intencion"]).lower(),
        sla=SLA_HORAS[r["prioridad"]],
        ticket=ticket_id,
    )


# ---------------------------------------------------------------- interfaz
try:
    modelo, palabra_a_id, config = cargar_recursos()
except Exception as e:  # muestra un error claro si faltan archivos
    st.error(f"No se pudo cargar el modelo: {e}")
    st.stop()

if "historial" not in st.session_state:
    st.session_state.historial = []

with st.sidebar:
    st.header("🎫 HelpDesk AI")
    st.write("Enrutador inteligente de tickets de soporte bancario.")
    st.markdown(
        "**Estudiante:** Angel Manuel Rivera Barahona  \n"
        "**Cuenta:** 202330010471  \n"
        "**Clase:** Computación en la Nube — Ing. Asalia Zavala"
    )
    st.divider()
    st.metric("Accuracy del modelo (prueba)", f"{config['accuracy_test'] * 100:.1f}%")
    st.caption(config.get("dataset", ""))
    st.subheader("SLA por prioridad")
    for prio, horas in SLA_HORAS.items():
        st.write(f"{COLOR_PRIORIDAD[prio]} **{prio}**: {horas} h")
    st.info("Modelo entrenado con Banking77 traducido al **español**.")

st.title("🎫 HelpDesk AI — Enrutador Inteligente de Tickets")
st.write(
    "Pega un correo, queja o ticket. La IA detecta el motivo, lo **enruta al departamento** "
    "correcto con su **prioridad y tiempo de respuesta (SLA)**, y genera una **respuesta sugerida** "
    "lista para enviar."
)

tab_uno, tab_lote, tab_hist = st.tabs(["Ticket individual", "Lote (CSV)", "Historial"])

with tab_uno:
    ejemplo = st.selectbox("Cargar un ejemplo", list(EJEMPLOS.keys()))
    col_a, col_b = st.columns([3, 1])
    with col_a:
        texto = st.text_area("Texto del ticket", value=EJEMPLOS[ejemplo], height=140,
                             placeholder="Ej. Me cobraron dos veces la misma compra...")
    with col_b:
        nombre = st.text_input("Nombre del cliente", value="")
        st.write("")
        enviar = st.button("Clasificar ticket", type="primary", width="stretch")

    if enviar:
        if not texto.strip():
            st.warning("Escribe el texto del ticket primero.")
        else:
            r = clasificar([texto], modelo, palabra_a_id, config)[0]
            ahora = datetime.now(HORA_HONDURAS)
            r["ticket_id"] = f"TCK-{ahora:%Y%m%d-%H%M%S}"
            r["vence"] = ahora + timedelta(hours=SLA_HORAS[r["prioridad"]])
            r["respuesta"] = respuesta_sugerida(r, nombre, r["ticket_id"])
            st.session_state.ultimo = r
            st.session_state.historial.insert(0, {
                "ticket": r["ticket_id"], "texto": texto, "motivo": legible(r["intencion"]),
                "departamento": r["departamento"], "prioridad": r["prioridad"],
                "confianza": round(r["confianza"], 3), "vence": f"{r['vence']:%d/%m %H:%M}",
            })

    # El último resultado se guarda en la sesión para que no desaparezca al editar la respuesta
    r = st.session_state.get("ultimo")
    if r:
        ticket_id, vence = r["ticket_id"], r["vence"]
        with st.container(border=True):
            fila1 = st.columns(2)
            fila1[0].markdown(f"**Departamento**  \n### {r['departamento']}")
            fila1[1].markdown(f"**Prioridad**  \n### {COLOR_PRIORIDAD[r['prioridad']]} {r['prioridad']}")
            fila2 = st.columns(2)
            fila2[0].markdown(f"**Motivo detectado**  \n### {legible(r['intencion'])}")
            fila2[1].markdown(f"**Confianza del modelo**  \n### {r['confianza'] * 100:.1f}%")

        if r["departamento"] == "Revisión manual":
            st.warning("Confianza baja: el ticket se envía a revisión manual por un agente.")
        elif r["prioridad"] == "Urgente":
            st.error(f"🚨 ALERTA: ticket urgente. Atender antes de {vence:%d/%m/%Y %H:%M}.")
        else:
            st.success(f"Ticket {ticket_id} asignado a **{r['departamento']}**. "
                       f"Responder antes de {vence:%d/%m/%Y %H:%M}.")

        st.subheader("Top 3 motivos posibles")
        st.bar_chart(pd.DataFrame(
            {"Probabilidad": [p for _, p in r["top3"]]},
            index=[legible(i) for i, _ in r["top3"]]))

        st.subheader("✉️ Respuesta sugerida (editable)")
        borrador = st.text_area("Respuesta", r["respuesta"], height=230,
                                key=f"resp_{ticket_id}", label_visibility="collapsed")
        st.download_button("Descargar respuesta (.txt)", borrador, file_name=f"{ticket_id}.txt")

with tab_lote:
    st.write("Sube un CSV con una columna **texto** para clasificar muchos tickets a la vez.")
    archivo = st.file_uploader("Archivo CSV", type="csv")
    if archivo is not None:
        datos = pd.read_csv(archivo)
        if "texto" not in datos.columns:
            st.error("El CSV debe tener una columna llamada 'texto'.")
        else:
            datos = datos.dropna(subset=["texto"])
            res = clasificar(datos["texto"].astype(str).tolist(), modelo, palabra_a_id, config)
            datos["motivo"] = [legible(r["intencion"]) for r in res]
            datos["departamento"] = [r["departamento"] for r in res]
            datos["prioridad"] = [r["prioridad"] for r in res]
            datos["confianza"] = [round(r["confianza"], 3) for r in res]
            st.dataframe(datos, width="stretch")
            st.bar_chart(datos["departamento"].value_counts())
            st.download_button("Descargar resultados (.csv)", datos.to_csv(index=False),
                               file_name="tickets_enrutados.csv")

with tab_hist:
    if st.session_state.historial:
        st.dataframe(pd.DataFrame(st.session_state.historial), width="stretch")
    else:
        st.write("Aún no has clasificado tickets en esta sesión.")

st.divider()
st.caption("HelpDesk AI · Angel Manuel Rivera Barahona · Cuenta 202330010471 · "
           "Computación en la Nube — UTH")

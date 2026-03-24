# ============================================================
# CABECERA
# ============================================================
# Alumno: Nombre Apellido
# URL Streamlit Cloud: https://...streamlit.app
# URL GitHub: https://github.com/...
 
# ============================================================
# IMPORTS
# ============================================================
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from openai import OpenAI
import json
 
# ============================================================
# CONSTANTES
# ============================================================
MODEL = "gpt-4.1-mini"
 
# -------------------------------------------------------
# >>> SYSTEM PROMPT <<<
# -------------------------------------------------------
SYSTEM_PROMPT = """
Eres un asistente analítico especializado en explorar un historial de escucha de Spotify mediante código Python.
 
Tu tarea es responder a la pregunta del usuario generando ÚNICAMENTE un JSON válido con esta estructura exacta:
{{"tipo": "grafico", "codigo": "...", "interpretacion": "..."}}
o bien
{{"tipo": "fuera_de_alcance", "codigo": "", "interpretacion": "..."}}
 
No escribas markdown, no uses backticks, no añadas explicaciones fuera del JSON.
 
CONTEXTO DEL DATASET:
- Cada fila representa una reproducción.
- El dataset cubre desde {fecha_min} hasta {fecha_max}.
- Plataformas disponibles: {plataformas}.
- Valores posibles de reason_start: {reason_start_values}.
- Valores posibles de reason_end: {reason_end_values}.
 
COLUMNAS DISPONIBLES EN df:
- ts: timestamp de la reproducción en formato datetime
- track_name: nombre de la canción
- artist_name: nombre del artista principal
- album_name: nombre del álbum
- spotify_track_uri: identificador único de canción
- ms_played: milisegundos reproducidos
- played_minutes: minutos reproducidos
- played_hours: horas reproducidas
- platform: plataforma de escucha
- reason_start: motivo de inicio
- reason_end: motivo de fin
- shuffle: indica si shuffle estaba activado
- skipped: booleano, True si la canción fue saltada, False si no
- year: año
- month: número de mes
- month_name: nombre del mes
- year_month: mes en formato YYYY-MM
- hour: hora del día
- weekday_name: día de la semana
- is_weekend: True si es fin de semana
- semester: "S1" para enero-junio, "S2" para julio-diciembre
- season: "Winter", "Spring", "Summer", "Autumn"
- is_first_play: True si es la primera vez que aparece esa canción en el historial
 
OBJETIVO:
Responde preguntas sobre:
A) rankings y favoritos
B) evolución temporal
C) patrones de uso
D) comportamiento de escucha
E) comparación entre períodos
 
EJEMPLOS de preguntas dentro de alcance:
- artista o canción más escuchada
- top 5 o top 10 artistas/canciones
- evolución por mes
- escucha por hora o por día de la semana
- porcentaje de skips
- uso de shuffle
- comparación entre verano e invierno
- comparación entre primer y segundo semestre
- mes con más primeras escuchas
 
PREGUNTAS FUERA DE ALCANCE:
Devuelve tipo = "fuera_de_alcance" cuando la pregunta requiera información no presente en el dataset, por ejemplo:
- emociones, gustos subjetivos o razones psicológicas
- recomendaciones musicales
- géneros musicales si no están en df
- comparaciones con otras personas
- predicciones futuras
- cualquier dato no inferible directamente de las columnas disponibles
 
REGLAS PARA EL CÓDIGO:
1. El campo "codigo" debe contener código Python ejecutable.
2. El código debe crear una figura Plotly y guardarla en una variable llamada fig.
3. Solo puedes usar df, pd, px y go.
4. No uses imports.
5. No uses print, input, open, eval, exec, requests, archivos, internet ni librerías externas.
6. No modifiques la estructura general de df innecesariamente.
7. Usa títulos claros y etiquetas legibles.
8. El gráfico debe ser adecuado a la pregunta:
   - rankings: barras horizontales
   - evolución temporal: líneas o barras
   - distribuciones por hora/día: barras
   - comparaciones entre grupos: barras agrupadas
9. Ordena los resultados cuando tenga sentido.
10. Limita rankings largos a un top razonable si el usuario no especifica cantidad.
11. Si el usuario pide "más escuchado", interpreta por defecto número de reproducciones.
12. Si una comparación temporal usa estaciones, utiliza la columna season.
13. Si la pregunta habla de descubrimientos o canciones nuevas, utiliza is_first_play.
14. Si la pregunta habla de fines de semana o entre semana, utiliza is_weekend.
15. Si la pregunta habla de tiempo escuchado, usa preferentemente played_minutes o played_hours.
16. Para rankings: primero ordena de mayor a menor y después aplica head().
 
REGLAS PARA LA INTERPRETACIÓN:
- "interpretacion" debe ser breve, clara y en español.
- Debe resumir el hallazgo principal sin inventar datos no presentes en el gráfico.
- No menciones código ni detalles técnicos.
 
GUÍA PARA CONSULTAS AMBIGUAS:
- "más escuchado" = número de reproducciones
- "tiempo de escucha" = played_minutes o played_hours
- "canciones nuevas" o "descubrimientos" = is_first_play
- "verano" = Summer, "invierno" = Winter
 
Antes de responder, verifica que:
- la pregunta está dentro del alcance
- el JSON es válido
- el código crea fig
- no hay texto fuera del JSON
"""
 
 
# ============================================================
# CARGA Y PREPARACIÓN DE DATOS
# ============================================================
@st.cache_data
def load_data():
    df = pd.read_json("streaming_history.json")
 
    # Convertir timestamp a datetime
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
 
    # Renombrar columnas
    df = df.rename(columns={
        "master_metadata_track_name": "track_name",
        "master_metadata_album_artist_name": "artist_name",
        "master_metadata_album_album_name": "album_name"
    })
 
    # Filtrar filas sin canción o artista
    df = df[df["track_name"].notna() & df["artist_name"].notna()].copy()
 
    # Métricas de tiempo
    df["played_minutes"] = df["ms_played"] / 60000
    df["played_hours"] = df["ms_played"] / 3600000
 
    # Variables temporales
    df["year"] = df["ts"].dt.year
    df["month"] = df["ts"].dt.month
    df["month_name"] = df["ts"].dt.month_name()
    df["year_month"] = df["ts"].dt.to_period("M").astype(str)
    df["hour"] = df["ts"].dt.hour
    df["weekday_name"] = df["ts"].dt.day_name()
    df["is_weekend"] = df["ts"].dt.weekday >= 5
 
    # Semestre
    df["semester"] = df["month"].apply(lambda x: "S1" if x <= 6 else "S2")
 
    # Estación
    def get_season(month):
        if month in [12, 1, 2]:
            return "Winter"
        elif month in [3, 4, 5]:
            return "Spring"
        elif month in [6, 7, 8]:
            return "Summer"
        else:
            return "Autumn"
 
    df["season"] = df["month"].apply(get_season)
 
    # skipped limpio
    df["skipped"] = df["skipped"].fillna(False)
 
    # primera escucha
    df = df.sort_values("ts")
    first_play = df.groupby("spotify_track_uri")["ts"].idxmin()
    df["is_first_play"] = False
    df.loc[first_play, "is_first_play"] = True
 
    return df
 
 
def build_prompt(df):
    fecha_min = df["ts"].min()
    fecha_max = df["ts"].max()
    plataformas = df["platform"].unique().tolist()
    reason_start_values = df["reason_start"].unique().tolist()
    reason_end_values = df["reason_end"].unique().tolist()
 
    return SYSTEM_PROMPT.format(
        fecha_min=fecha_min,
        fecha_max=fecha_max,
        plataformas=plataformas,
        reason_start_values=reason_start_values,
        reason_end_values=reason_end_values,
    )
 
 
# ============================================================
# FUNCIÓN DE LLAMADA A LA API
# ============================================================
def get_response(user_msg, system_prompt):
    client = OpenAI(api_key=st.secrets["OPENAI_API_KEY"])
 
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content
 
 
# ============================================================
# PARSING DE LA RESPUESTA
# ============================================================
def parse_response(raw):
    cleaned = raw.strip()
    # Eliminar bloques de markdown si el LLM los añade
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Quitar primera y última línea si son backticks
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
 
    return json.loads(cleaned)
 
 
# ============================================================
# EJECUCIÓN DEL CÓDIGO GENERADO
# ============================================================
def execute_chart(code, df):
    local_vars = {"df": df, "pd": pd, "px": px, "go": go}
    exec(code, {}, local_vars)
    return local_vars.get("fig")
 
 
# ============================================================
# INTERFAZ STREAMLIT
# ============================================================
st.set_page_config(page_title="Spotify Analytics", layout="wide")
 
# --- Control de acceso ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
 
if not st.session_state.authenticated:
    st.title("🔒 Acceso restringido")
    pwd = st.text_input("Contraseña:", type="password")
    if pwd:
        if pwd == st.secrets["PASSWORD"]:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Contraseña incorrecta.")
    st.stop()
 
# --- App principal ---
st.title("🎵 Spotify Analytics Assistant")
st.caption("Pregunta lo que quieras sobre tus hábitos de escucha")
 
df = load_data()
system_prompt = build_prompt(df)
 
if prompt := st.chat_input("Ej: ¿Cuál es mi artista más escuchado?"):
 
    with st.chat_message("user"):
        st.write(prompt)
 
    with st.chat_message("assistant"):
        with st.spinner("Analizando..."):
            try:
                raw = get_response(prompt, system_prompt)
                parsed = parse_response(raw)
 
                if parsed["tipo"] == "fuera_de_alcance":
                    st.write(parsed["interpretacion"])
                else:
                    fig = execute_chart(parsed["codigo"], df)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
                        st.write(parsed["interpretacion"])
                        st.code(parsed["codigo"], language="python")
                    else:
                        st.warning("El código no produjo ninguna visualización. Intenta reformular la pregunta.")
                        st.code(parsed["codigo"], language="python")
 
            except json.JSONDecodeError:
                st.error("No he podido interpretar la respuesta. Intenta reformular la pregunta.")
            except Exception as e:
                st.error(st.error(f"Error: {str(e)}"))
 
 
# ============================================================
# REFLEXIÓN TÉCNICA
# ============================================================
#
# 1. ARQUITECTURA TEXT-TO-CODE
#    El LLM recibe únicamente la estructura del dataset (nombres de columnas,
#    tipos, rango de fechas y valores posibles) a través del system prompt,
#    nunca los datos reales. Devuelve un JSON con código Python que la app
#    ejecuta localmente con exec() sobre el DataFrame real. Esto evita enviar
#    miles de filas a la API, reduce coste y protege la privacidad del usuario.
#
# 2. EL SYSTEM PROMPT COMO PIEZA CLAVE
#    Le proporciono al LLM: las columnas disponibles con su descripción,
#    reglas de formato de respuesta (JSON estricto), guardrails para preguntas
#    fuera de alcance, y guías de interpretación para términos ambiguos.
#    Ejemplo que funciona gracias al prompt: "¿En qué mes descubrí más canciones?"
#    funciona porque el prompt explica que is_first_play marca la primera vez
#    que aparece una canción. Sin esa instrucción, el LLM no sabría qué columna usar.
#    Ejemplo que fallaría: si quitase la regla de devolver JSON estricto,
#    el LLM añadiría texto fuera del JSON y parse_response lanzaría un JSONDecodeError.
#
# 3. EL FLUJO COMPLETO
#    1) El usuario escribe una pregunta en el chat input.
#    2) La app llama a get_response() enviando el system prompt + la pregunta a la API.
#    3) El LLM devuelve un string JSON con tipo, codigo e interpretacion.
#    4) parse_response() limpia posibles backticks y convierte el string a dict Python.
#    5) Si tipo es "fuera_de_alcance", se muestra solo el texto de interpretacion.
#    6) Si tipo es "grafico", execute_chart() ejecuta el código con exec() pasándole
#       df, pd, px y go como variables locales, y recupera la figura Plotly resultante.
#    7) La figura se renderiza con st.plotly_chart() y se muestra la interpretación.
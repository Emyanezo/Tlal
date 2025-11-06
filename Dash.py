# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Dashboard por capas")

# Simular datos
df = pd.DataFrame({
    "region": ["Norte","Norte","Centro","Centro","Sur","Sur"]*3,
    "categoria": ["A","B","C"]*6,
    "mes": list(range(1,7))*3,
    "valor": [100,120,90,150,80,110, 60,70,55,90,45,60, 30,40,25,50,20,35]
})

# Cachear agregados
@st.cache_data
def agg_data():
    return df.groupby(["region","mes"], as_index=False)["valor"].sum()

agg = agg_data()

# UI: pestañas
tab1, tab2 = st.tabs(["📊 Resumen", "🔎 Detalle"])

with tab1:
    st.header("Resumen por región (capas)")
    # Crear figura con capas/traces
    fig = go.Figure()
    regiones = agg['region'].unique()
    for i, r in enumerate(regiones):
        sub = agg[agg['region'] == r]
        fig.add_trace(go.Scatter(
            x=sub['mes'], y=sub['valor'], mode='lines+markers',
            name=f"{r}",
            visible=True if i==0 else "legendonly"  # muestra solo la primera inicialmente
        ))
    fig.update_layout(title="Ventas mensuales por región (usa la leyenda para activar capas)",
                      xaxis_title="Mes", yaxis_title="Valor", hovermode="closest")

    # Mostrar gráfico plotly
    a = st.plotly_chart(fig, use_container_width=True)

    st.write("Tip: haz clic en una serie (línea) para ver detalle abajo.")

    # Capturar clickData para drilldown simple (si el usuario hace clic en un punto)
    click = st.session_state.get("last_click", None)

    # Guardar clickData en session_state usando plotly's relayout? Streamlit devuelve events in chart only via plotly_events? 
    # Streamlit's standard plotly_chart does not provide native click callback; however you can use st.plotly_chart + st.button or
    # alternatively use plotly_events from streamlit-plotly-events component. Here we emulate drilldown via selector.
    col1, col2 = st.columns([1,3])
    with col1:
        sel_region = st.selectbox("Selecciona región para ver capas", options=regiones)
        if st.button("Mostrar detalle de región"):
            st.session_state['selected_region'] = sel_region
    with col2:
        st.write("Detalle rápido:")
        sel = st.session_state.get('selected_region', regiones[0])
        st.write(f"Mostrando datos de **{sel}**")
        st.dataframe(df[df['region']==sel].reset_index(drop=True))

with tab2:
    st.header("Página de detalle / drill-down")
    selected = st.session_state.get('selected_region', None)
    if not selected:
        st.info("Selecciona una región en la pestaña Resumen para ver detalle, o elige abajo.")
        selected = st.selectbox("Selecciona región para explorar", opciones=agg['region'].unique())
    else:
        st.success(f"Explorando: {selected}")
    # Mostrar gráfico detallado por categoría para la región seleccionada
    det = df[df['region']==selected]
    fig2 = px.bar(det, x='mes', y='valor', color='categoria', barmode='group',
                  title=f"Detalle por categoría - {selected}")
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Ver tabla completa"):
        st.dataframe(det.sort_values(['mes','categoria']).reset_index(drop=True))

# small footer controls
st.sidebar.header("Controles")
if st.sidebar.button("Reset selección"):
    if 'selected_region' in st.session_state:
        del st.session_state['selected_region']
    st.experimental_rerun()

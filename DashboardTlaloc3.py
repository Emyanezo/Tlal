# Dashboard2.py
import os
from pathlib import Path
import glob
import unicodedata
import traceback

import numpy as np
import pandas as pd
import polars as pl
import geopandas as gpd
import pydeck as pdk

from dash import Dash, html, dcc, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
import dash_deck
import plotly.express as px
from dash import dash_table

# ------------------ Garantizar carpeta del script como working dir ------------------
BASE_DIR = Path(__file__).resolve().parent
os.chdir(BASE_DIR)
print("Working dir:", BASE_DIR)

# ---------- 0) Paths (ajusta si hace falta) ----------
CSV_PARQUET = "Basesiap.parquet"
GDF_PARQUET = "00mun.parquet"

# ---------- Helpers ----------
def normalize_text(text):
    """Normaliza texto removiendo acentos y convirtiendo a minúsculas para matching"""
    if pd.isna(text) or text == "":
        return ""
    text = unicodedata.normalize('NFD', str(text))
    text = ''.join(c for c in text if unicodedata.category(c) != 'Mn')
    return text.lower().strip()

def clean_numeric_col(s):
    if s.dtype == object:
        return s.str.replace(r"[^\d\.\-]", "", regex=True).replace("", np.nan).astype(float)
    return s


# ---------- 1) Cargar y limpiar datos (desde parquet) ----------
def load_df():
    df = None
    # prefer Parquet local
    if os.path.exists(CSV_PARQUET):
        try:
            df = pd.read_parquet(CSV_PARQUET)
            print("Bases cargadas desde parquet. Filas:", len(df))
        except Exception as e:
            print("Error leyendo Basesiap.parquet:", e)
            df = None

 

    # Normalizaciones mínimas para compatibilidad
    df.columns = [c.replace("\n", " ").strip() for c in df.columns]
    # rename heurístico: mantener compatibilidad con versiones previas
    rename_map = {}
    for c in df.columns:
        simple = c.lower().replace(" ", "_").replace(".", "").replace("%", "pct").replace("/", "_").replace("(", "").replace(")", "")
        rename_map[c] = simple
    df = df.rename(columns=rename_map)


    # asegurar algunas columnas como strings
    for col in ["estado", "municipio", "cultivo"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    # intentar año en int
    if "año" not in df.columns and "ano" in df.columns:
        try:
            df["año"] = pd.to_numeric(df["ano"], errors="coerce").astype("Int64")
        except Exception:
            pass
    elif "año" in df.columns:
        try:
            df["año"] = pd.to_numeric(df["año"], errors="coerce").astype("Int64")
        except Exception:
            pass

    # convertir columnas numéricas heurísticas
    numeric_cols = [col for col in df.columns if any(k in col for k in ["sup", "rend", "rndmnto", "precio", "cosech", "sembr", "siniestr"])]
    for col in numeric_cols:
        try:
            df[col] = clean_numeric_col(df[col])
        except Exception:
            pass

    # ingreso_est (si es aplicable)
    col_cosech = next((c for c in df.columns if "cosech" in c and "sup" in c), None)
    col_rend = next((c for c in df.columns if "rend" in c), None)
    col_price = next((c for c in df.columns if "precio" in c), None)
    if col_cosech and col_rend and col_price:
        df["ingreso_est"] = df[col_cosech] * df[col_rend] * df[col_price]
    else:
        df["ingreso_est"] = np.nan

    return df

def load_df_pl():
    if not os.path.exists(CSV_PARQUET):
        raise FileNotFoundError(f"No existe '{CSV_PARQUET}' en {BASE_DIR}")

    try:
        df = pl.read_parquet(CSV_PARQUET)
        print("Bases cargadas desde parquet (Polars). Filas:", df.height)
    except Exception as e:
        print("Error leyendo Basesiap.parquet con Polars:", e)
        df_pd = pd.read_parquet(CSV_PARQUET)
        df = pl.from_pandas(df_pd)

    # Normalizar nombres de columnas
    rename_map = {}
    for c in df.columns:
        simple = c.replace("\n", " ").strip()
        simple = simple.lower().replace(" ", "_").replace(".", "").replace("%", "pct").replace("/", "_").replace("(", "").replace(")", "")
        rename_map[c] = simple
    df = df.rename(rename_map)

    # columnas string
    str_cols = [col for col in ["estado", "municipio", "cultivo"] if col in df.columns]
    if str_cols:
        df = df.with_columns([pl.col(col).cast(pl.Utf8).str.strip_chars().alias(col) for col in str_cols])

    # año a entero
    if "año" not in df.columns and "ano" in df.columns:
        df = df.with_columns(pl.col("ano").cast(pl.Int64).alias("año"))
    elif "año" in df.columns:
        df = df.with_columns(pl.col("año").cast(pl.Int64).alias("año"))

    # columnas numéricas
    numeric_cols = [col for col in df.columns if any(k in col for k in ["sup", "rend", "rndmnto", "precio", "cosech", "sembr", "siniestr"])]
    if numeric_cols:
        df = df.with_columns([
            pl.col(col).cast(pl.Utf8).str.replace_all(r"[^\d\.\-]", "").cast(pl.Float64, strict=False).alias(col)
            for col in numeric_cols
        ])

    # ingreso estimado
    col_cosech = next((c for c in df.columns if "cosech" in c and "sup" in c), None)
    col_rend = next((c for c in df.columns if "rend" in c), None)
    col_price = next((c for c in df.columns if "precio" in c), None)
    if col_cosech and col_rend and col_price:
        df = df.with_columns((pl.col(col_cosech) * pl.col(col_rend) * pl.col(col_price)).alias("ingreso_est"))
    else:
        df = df.with_columns(pl.lit(None).cast(pl.Float64).alias("ingreso_est"))

    return df

df = load_df_pl()

# ---------- 1.5) Cargar geoparquet / shapefile con fallbacks ----------
def load_gdf():
    gdf = None
    # 1) Intentar geopandas read_parquet
    if os.path.exists(GDF_PARQUET):
        try:
            print("Intentando gpd.read_parquet(...) sobre", GDF_PARQUET)
            gdf = gpd.read_parquet(GDF_PARQUET)
            print("GeoParquet cargado OK:", len(gdf), "features")
            return gdf
        except Exception as e:
            print("gpd.read_parquet falló:", e)
            gdf = None


gdf_municipios = load_gdf()

# Normalizaciones rápidas sobre gdf (asegura columnas necesarias)
if "NOMGEO" in gdf_municipios.columns:
    gdf_municipios['municipio_normalizado'] = gdf_municipios['NOMGEO'].apply(normalize_text)
else:
    name_col = next((c for c in gdf_municipios.columns if "nom" in c.lower() or "name" in c.lower()), None)
    if name_col:
        gdf_municipios['municipio_normalizado'] = gdf_municipios[name_col].apply(normalize_text)
    else:
        gdf_municipios['municipio_normalizado'] = ""

if 'CVE_ENT' in gdf_municipios.columns:
    gdf_municipios['CVE_ENT'] = gdf_municipios['CVE_ENT'].astype(str).str.zfill(2)
else:
    gdf_municipios['CVE_ENT'] = ""

print(f"Shapefile/Parquet cargado: {len(gdf_municipios)} features")

# ---------- 2) Inicializar app ----------
app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server

# Agregar estilos CSS personalizados para tema oscuro
custom_css = """
<style>
    /* Fondo oscuro global */
    body {
        background-color: #0a0e27 !important;
        color: #ffffff !important;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
    }
    .container-fluid {
        background-color: #0a0e27 !important;
    }
    .custom-dropdown .Select-control { border-radius: 8px !important; border: 2px solid #1a1f3a !important; box-shadow: 0 2px 4px rgba(0,0,0,0.3) !important; transition: all 0.3s ease !important; background-color: #1a1f3a !important; color: #ffffff !important; }
    .custom-dropdown .Select-control:hover { border-color: #3498db !important; box-shadow: 0 4px 8px rgba(52, 152, 219, 0.4) !important; }
    .custom-dropdown.is-focused .Select-control { border-color: #3498db !important; box-shadow: 0 4px 12px rgba(52, 152, 219, 0.5) !important; }
    .custom-dropdown .Select-value-label { color: #ffffff !important; }
    .custom-dropdown .Select-placeholder { color: #95a5a6 !important; }
    .custom-dropdown .Select-menu-outer { border-radius: 8px !important; border: 2px solid #1a1f3a !important; box-shadow: 0 4px 12px rgba(0,0,0,0.5) !important; margin-top: 4px !important; background-color: #1a1f3a !important; }
    .custom-dropdown .Select-option { padding: 10px 15px !important; transition: all 0.2s ease !important; background-color: #1a1f3a !important; color: #ffffff !important; }
    .custom-dropdown .Select-option:hover { background-color: #3498db !important; color: white !important; }
    .custom-dropdown .Select-option.is-selected { background-color: #2980b9 !important; color: white !important; }
    .custom-input { background-color: #1a1f3a !important; color: #ffffff !important; border: 2px solid #1a1f3a !important; }
    .custom-input::placeholder { color: #95a5a6 !important; }
    .custom-input:focus { outline: none !important; border-color: #3498db !important; box-shadow: 0 0 0 3px rgba(52, 152, 219, 0.2) !important; background-color: #1a1f3a !important; }
    .filter-container { background-color: #1a1f3a !important; border: 2px solid #1a1f3a !important; }
    .card { background-color: #1a1f3a !important; border: 1px solid #2d3748 !important; color: #ffffff !important; }
    .js-plotly-plot { background-color: transparent !important; }
</style>
"""
app.index_string = app.index_string.replace('</head>', custom_css + '</head>')

# listas para dropdowns (limpiar nulos y espacios)
def make_unique_list(values):
    if values is None:
        return []
    if isinstance(values, pl.Series):
        arr = [v for v in values.to_list() if v is not None]
    elif isinstance(values, pd.Series):
        arr = values.dropna().astype(str).str.strip().tolist()
    elif isinstance(values, list):
        arr = [str(v).strip() for v in values if v is not None]
    else:
        try:
            arr = list(values)
        except Exception:
            arr = []
    arr = [a for a in arr if a != ""]
    try:
        nums = [float(a) for a in arr]
        if len(nums) == len(arr):
            return sorted({int(n) for n in nums})
    except Exception:
        pass
    return sorted(set(arr))

def col_values(df_pl: pl.DataFrame, col: str):
    return df_pl[col] if col in df_pl.columns else None

anos = make_unique_list(col_values(df, "año")) if "año" in df.columns else []
estados = make_unique_list(col_values(df, "estado")) if "estado" in df.columns else []
cultivos = make_unique_list(col_values(df, "cultivo")) if "cultivo" in df.columns else []
municipios = make_unique_list(col_values(df, "municipio")) if "municipio" in df.columns else []

# ---------- 3) Layout ----------
def make_kpi_card(title, value, subtitle="", icon=""):
    display_value = value
    if isinstance(value, (int, float)) and not pd.isna(value):
        display_value = f"{value:,.0f}"
    return dbc.Card(
        dbc.CardBody([
            html.Div([
                html.Div(icon, style={"fontSize": "24px", "marginBottom": "8px"}),
                html.H6(title, className="card-title", style={"color": "#95a5a6", "fontSize": "12px", "textTransform": "uppercase", "letterSpacing": "1px"}),
                html.H3(display_value, className="card-text", style={"color": "#ffffff", "fontWeight": "700", "margin": "8px 0"}),
                html.Small(subtitle, style={"color": "#7f8c8d", "fontSize": "11px"})
            ])
        ]),
        className="m-1",
        style={
            "minWidth": "180px",
            "backgroundColor": "#1a1f3a",
            "border": "1px solid #2d3748",
            "borderRadius": "12px",
            "boxShadow": "0 4px 6px rgba(0,0,0,0.3)",
            "transition": "all 0.3s ease"
        }
    )

app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.Div([
                html.H1("🌾 Dashboard Agrícola", style={"color": "#ffffff", "fontWeight": "700", "margin": "0", "fontSize": "32px"}),
                html.P("Análisis de superficie sembrada y producción agrícola", style={"color": "#95a5a6", "margin": "5px 0 0 0", "fontSize": "14px"})
            ])
        ], width=8),
        dbc.Col([
            dbc.Button("🔄 Recargar datos", id="btn-reload", color="primary", className="me-2", style={"fontSize": "14px", "fontWeight": "600", "padding": "12px 24px", "borderRadius": "8px", "backgroundColor": "#3498db", "border": "none"})
        ], width=4, style={"textAlign": "right", "display": "flex", "alignItems": "center", "justifyContent": "flex-end"})
    ], align="center", className="mb-4", style={"paddingTop": "20px"}),

    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div([
                html.H5("🔍 Filtros de Búsqueda", className="mb-4", style={"color": "#ffffff", "fontWeight": "600", "borderBottom": "3px solid #3498db", "paddingBottom": "10px"})
            ]),
            dbc.Row([
                dbc.Col(html.Div([html.Label("📅 Año", style={"fontWeight": "600","color": "#ffffff","marginBottom": "8px","fontSize": "15px"}), dcc.Dropdown(options=[{"label": "Todos", "value": "ALL"}] + [{"label": a, "value": a} for a in anos], value=[anos[-1]] if anos else None, id="filter-year", multi=True, placeholder="Selecciona uno o más años", className="custom-dropdown")], className="filter-container", style={"padding":"10px"}), width=2),
                dbc.Col(html.Div([html.Label("🗺️ Estado", style={"fontWeight": "600","color": "#ffffff","marginBottom": "8px","fontSize": "15px"}), dcc.Dropdown(options=[{"label": "Todos", "value": "ALL"}] + [{"label": e, "value": e} for e in estados], id="filter-estado", multi=True, placeholder="Selecciona uno o más estados", className="custom-dropdown")], className="filter-container", style={"padding":"10px"}), width=3),
                dbc.Col(html.Div([html.Label("�️ Municipio", style={"fontWeight": "600","color": "#ffffff","marginBottom": "8px","fontSize": "15px"}), dcc.Dropdown(options=[{"label": "Todos", "value": "ALL"}] + [{"label": m, "value": m} for m in municipios], id="filter-municipio", multi=True, placeholder="Selecciona uno o más municipios", className="custom-dropdown")], className="filter-container", style={"padding":"10px"}), width=3),
                dbc.Col(html.Div([html.Label("� Cultivo", style={"fontWeight": "600","color": "#ffffff","marginBottom": "8px","fontSize": "15px"}), dcc.Dropdown(options=[{"label": "Todos", "value": "ALL"}] + [{"label": c, "value": c} for c in cultivos], id="filter-cultivo", multi=True, placeholder="Selecciona uno o más cultivos", className="custom-dropdown")], className="filter-container", style={"padding":"10px"}), width=4),
            ], className="g-3"),
            dbc.Row([
                dbc.Col(html.Div([html.Label("🔎 Búsqueda", style={"fontWeight": "600","color": "#ffffff","marginBottom": "8px","fontSize": "15px"}), dcc.Input(id="filtro-text", placeholder="Buscar en municipios, estados...", type="text", className="custom-input", style={"width":"100%","padding":"10px 15px","borderRadius":"8px"})], className="filter-container", style={"padding":"10px"}), width=12),
            ], className="g-3")
        ]), className="mb-4", style={"borderRadius":"15px"}), width=12)
    ]),

    # ---------- NUEVO: KPIs a la izquierda + Mapa a la derecha (ocupando más espacio) ----------
    dbc.Row([
        # Columna izquierda: KPIs (vertical)
        dbc.Col(
            html.Div(
                id="kpis-row",
                style={
                    "display": "flex",
                    "flexDirection": "column",
                    "gap": "12px",
                    "alignItems": "stretch",
                    "paddingRight": "10px"
                }
            ),
            width=3,
            style={"maxHeight": "calc(100vh - 160px)", "overflowY": "auto"}
        ),

        # Columna derecha: Mapa arriba + Gráficos debajo dentro de la misma columna
        dbc.Col(
            [
                dbc.Card([
                    dbc.CardBody([
                        html.Div([
                            html.H5("🗺️ Mapa de Superficie Sembrada", style={"color": "#ffffff","fontWeight": "600","marginBottom": "6px"}),
                            html.P("Visualización geográfica de la superficie sembrada por municipio", style={"color": "#95a5a6","fontSize": "12px","marginTop": "0","marginBottom": "8px"}),
                            html.Div(id="mapa-municipios", style={"height": "560px", "borderRadius": "10px", "overflow": "hidden"})
                        ])
                    ])
                ], style={"backgroundColor": "#1a1f3a", "border": "1px solid #2d3748", "borderRadius": "12px", "boxShadow": "0 4px 6px rgba(0,0,0,0.25)", "marginBottom": "12px"}),

                dbc.Row([
                    dbc.Col(dbc.Card(dbc.CardBody([html.H6("📊 Superficie por Cultivo", style={"color":"#ffffff","fontWeight":"600"}), dcc.Graph(id="graf-cultivo", style={"height":"300px"})])), width=7),
                    dbc.Col(dbc.Card(dbc.CardBody([html.H6("📈 Rendimiento por Año", style={"color":"#ffffff","fontWeight":"600"}), dcc.Graph(id="graf-rendimiento", style={"height":"300px"})])), width=5)
                ], className="g-3")
            ],
            width=9
        )
    ], className="mb-4"),
    # ---------- FIN BLOQUE NUEVO ----------

    # Tabla de datos
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H5("📋 Tabla de Registros Filtrados", style={"color": "#ffffff", "fontWeight": "600", "marginBottom": "15px"}),
                    dash_table.DataTable(
                        id="table",
                        columns=[{"name": c, "id": c} for c in df.columns],
                        page_size=10,
                        style_table={"overflowX": "auto", "backgroundColor": "#1a1f3a"},
                        style_cell={"backgroundColor": "#1a1f3a", "color": "#ffffff", "border": "1px solid #2d3748", "textAlign": "left", "padding": "10px"},
                        style_header={"backgroundColor": "#2d3748", "color": "#ffffff", "fontWeight": "600", "border": "1px solid #2d3748"},
                        sort_action="native",
                        filter_action="native"
                    )
                ])
            ], style={"backgroundColor": "#1a1f3a", "border": "1px solid #2d3748", "borderRadius": "15px", "boxShadow": "0 4px 6px rgba(0,0,0,0.3)"})
        ], width=12)
    ]),

    dbc.Modal([dbc.ModalHeader(dbc.ModalTitle("Detalle del conjunto seleccionado")), dbc.ModalBody(html.Div(id="modal-body")), dbc.ModalFooter(dbc.Button("Cerrar", id="close-modal", className="ms-auto", n_clicks=0))], id="modal", is_open=False, size="xl"),
], fluid=True)

# ---------- 4) Callbacks ----------
def expand_all_filter(filter_value, all_values):
    """Si el filtro contiene 'ALL', lo reemplaza con todos los valores disponibles"""
    if not filter_value:
        return None
    if isinstance(filter_value, list):
        if "ALL" in filter_value:
            return all_values
        return filter_value
    else:
        if filter_value == "ALL":
            return all_values
        return filter_value

@app.callback(
    Output("mapa-municipios", "children"),
    Input("filter-estado", "value"),
    Input("filter-year", "value"),
    Input("filter-cultivo", "value"),
    Input("filter-municipio", "value")
)
def update_map(estado, year, cultivo, municipio):
    try:
        estado_expanded = expand_all_filter(estado, estados)
        if not estado_expanded or (isinstance(estado_expanded, list) and len(estado_expanded) == 0):
            view_state = pdk.ViewState(latitude=23.6345, longitude=-102.5528, zoom=5)
            layer = pdk.Layer("GeoJsonLayer", data=gdf_municipios.__geo_interface__, stroked=True, filled=True, get_fill_color=[200,200,200,100], get_line_color=[255,255,255], get_line_width=1)
            r = pdk.Deck(layers=[layer], initial_view_state=view_state, map_provider="carto")
            deck_component = dash_deck.DeckGL(r.to_json(), id="deck-map", mapboxKey="", style={"width":"100%","height":"100%","position":"relative","zIndex":0})
            return html.Div(deck_component, style={"height":"560px","width":"100%","position":"relative","zIndex":0})

        year_expanded = expand_all_filter(year, anos)
        cultivo_expanded = expand_all_filter(cultivo, cultivos)
        municipio_expanded = expand_all_filter(municipio, municipios)

        dff = df.clone()
        if estado_expanded:
            if isinstance(estado_expanded, list):
                dff = dff.filter(pl.col("estado").is_in(estado_expanded))
            else:
                dff = dff.filter(pl.col("estado") == estado_expanded)
        if year_expanded:
            try:
                if isinstance(year_expanded, list):
                    dff = dff.filter(pl.col("año").is_in([int(y) for y in year_expanded]))
                else:
                    dff = dff.filter(pl.col("año") == int(year_expanded))
            except Exception:
                pass
        if cultivo_expanded:
            if isinstance(cultivo_expanded, list):
                dff = dff.filter(pl.col("cultivo").is_in(cultivo_expanded))
            else:
                dff = dff.filter(pl.col("cultivo") == cultivo_expanded)
        if municipio_expanded:
            if isinstance(municipio_expanded, list):
                dff = dff.filter(pl.col("municipio").is_in(municipio_expanded))
            else:
                dff = dff.filter(pl.col("municipio") == municipio_expanded)

        col_sem = next((c for c in dff.columns if "sembr" in c and ("sup" in c or "ha" in c)), None)
        if dff.is_empty() or not col_sem:
            view_state = pdk.ViewState(latitude=23.6345, longitude=-102.5528, zoom=5)
            layer = pdk.Layer("GeoJsonLayer", {"type":"FeatureCollection","features":[]}, stroked=True, filled=True, get_fill_color=[200,200,200,100], get_line_color=[255,255,255], get_line_width=1)
            r = pdk.Deck(layers=[layer], initial_view_state=view_state, map_provider="carto")
            deck_component = dash_deck.DeckGL(r.to_json(), id="deck-map", mapboxKey="", style={"width":"100%","height":"100%","position":"relative","zIndex":0})
            return html.Div(deck_component, style={"height":"560px","width":"100%","position":"relative","zIndex":0})

        municipios_data = (
            dff.group_by("municipio").agg(pl.col(col_sem).sum().alias(col_sem))
        )
        municipios_data = municipios_data.filter(pl.col(col_sem).is_not_null() & (pl.col(col_sem) > 0))
        municipios_data_pd = municipios_data.to_pandas()
        municipios_data_pd['municipio_normalizado'] = municipios_data_pd['municipio'].apply(normalize_text)

        estado_to_cve = {
            "Aguascalientes": "01", "Baja California": "02", "Baja California Sur": "03",
            "Campeche": "04", "Coahuila de Zaragoza": "05", "Colima": "06",
            "Chiapas": "07", "Chihuahua": "08", "Ciudad de México": "09",
            "Durango": "10", "Guanajuato": "11", "Guerrero": "12",
            "Hidalgo": "13", "Jalisco": "14", "México": "15",
            "Michoacán de Ocampo": "16", "Morelos": "17", "Nayarit": "18",
            "Nuevo León": "19", "Oaxaca": "20", "Puebla": "21",
            "Querétaro": "22", "Quintana Roo": "23", "San Luis Potosí": "24",
            "Sinaloa": "25", "Sonora": "26", "Tabasco": "27",
            "Tamaulipas": "28", "Tlaxcala": "29", "Veracruz de Ignacio de la Llave": "30",
            "Yucatán": "31", "Zacatecas": "32"
        }

        if estado_expanded:
            if isinstance(estado_expanded, list):
                cve_ent_list = [estado_to_cve.get(e, None) for e in estado_expanded if estado_to_cve.get(e, None)]
                if cve_ent_list:
                    gdf_filtered = gdf_municipios[gdf_municipios['CVE_ENT'].isin(cve_ent_list)].copy()
                else:
                    estado_norms = [normalize_text(e) for e in estado_expanded]
                    mask = gdf_municipios['municipio_normalizado'].str.contains('|'.join(estado_norms), na=False, regex=True)
                    gdf_filtered = gdf_municipios[mask].copy()
                    if gdf_filtered.empty:
                        gdf_filtered = gdf_municipios.copy()
            else:
                cve_ent = estado_to_cve.get(estado_expanded, None)
                if cve_ent:
                    gdf_filtered = gdf_municipios[gdf_municipios['CVE_ENT'] == cve_ent].copy()
                else:
                    estado_norm = normalize_text(estado_expanded)
                    gdf_filtered = gdf_municipios[gdf_municipios['municipio_normalizado'].str.contains(estado_norm, na=False)].copy()
                    if gdf_filtered.empty:
                        gdf_filtered = gdf_municipios.copy()
        else:
            gdf_filtered = gdf_municipios.copy()

        if not municipios_data_pd.empty:
            if 'municipio_normalizado' not in gdf_filtered.columns:
                gdf_filtered['municipio_normalizado'] = gdf_filtered.get('NOMGEO', '').apply(normalize_text)
            gdf_filtered = gdf_filtered.merge(municipios_data_pd[['municipio_normalizado', col_sem]], on='municipio_normalizado', how='left')
            gdf_filtered['sup_sembrada'] = gdf_filtered[col_sem].fillna(0)
        else:
            gdf_filtered['sup_sembrada'] = 0

        if gdf_filtered['sup_sembrada'].notna().any():
            max_sup = gdf_filtered['sup_sembrada'].max() if gdf_filtered['sup_sembrada'].max() > 0 else 1
            min_sup = gdf_filtered['sup_sembrada'].min()
        else:
            max_sup, min_sup = 1, 0

        def get_color(sup):
            if pd.isna(sup) or sup == 0:
                return [200, 200, 200, 120]
            ratio = (sup - min_sup) / (max_sup - min_sup) if max_sup > min_sup else 0
            if ratio < 0.33:
                r, g, b = 255, int(255 - (128 * (ratio / 0.33))), int(212 - (212 * (ratio / 0.33)))
            elif ratio < 0.66:
                r, g, b = 255, int(127 - (127 * ((ratio - 0.33) / 0.33))), 0
            else:
                r = int(255 - (127 * ((ratio - 0.66) / 0.34)))
                g, b = 0, int(38 * ((ratio - 0.66) / 0.34))
            return [max(0,int(r)), max(0,int(g)), max(0,int(b)), 180]

        gdf_filtered['fill_color'] = gdf_filtered['sup_sembrada'].apply(get_color)

        if len(gdf_filtered) > 0:
            bounds = gdf_filtered.total_bounds
            center_lon = float((bounds[0] + bounds[2]) / 2.0)
            center_lat = float((bounds[1] + bounds[3]) / 2.0)
            zoom_level = 7
        else:
            center_lat, center_lon, zoom_level = 23.6345, -102.5528, 5

        geojson_dict = gdf_filtered.to_crs(epsg=4326).__geo_interface__.copy()
        for i, feat in enumerate(geojson_dict.get('features', [])):
            props = feat.setdefault('properties', {})
            try:
                row = gdf_filtered.reset_index(drop=True).iloc[i]
                props['fill_color'] = list(row['fill_color']) if 'fill_color' in row else [200,200,200,120]
                props['sup_sembrada'] = float(row.get('sup_sembrada', 0) or 0)
                props['NOMGEO'] = row.get('NOMGEO', row.get('municipio_normalizado', ''))
            except Exception:
                props['fill_color'] = [200,200,200,120]
                props['sup_sembrada'] = 0
                props['NOMGEO'] = props.get('NOMGEO', '')

        layer = pdk.Layer("GeoJsonLayer", geojson_dict, stroked=True, filled=True, get_fill_color="properties.fill_color", get_line_color=[255,255,255], get_line_width=1, pickable=True, auto_highlight=True)

        view_state = pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=zoom_level, pitch=0, bearing=0)
        tooltip_html = "<b>{NOMGEO}</b><br/>Superficie sembrada: {sup_sembrada} ha"

        deck = pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip={"html": tooltip_html, "style": {"color": "white"}}, map_provider="carto")

        deck_component = dash_deck.DeckGL(deck.to_json(), id="deck-map", mapboxKey="", style={"width":"100%","height":"100%","position":"relative","zIndex":0})
        return html.Div(deck_component, style={"height":"560px","width":"100%","position":"relative","zIndex":0})

    except Exception as e:
        print("Error al generar el mapa:", e)
        traceback.print_exc()
        return html.Div([html.H5("Error al cargar el mapa"), html.P(str(e), style={"color":"red"})], style={"padding":"20px"})

@app.callback(
    Output("filter-municipio", "options"),
    Input("filter-estado", "value")
)
def update_municipio_options(estado):
    estado_expanded = expand_all_filter(estado, estados)
    if not estado_expanded or (isinstance(estado_expanded, list) and len(estado_expanded) == 0):
        opts = [{"label": "Todos", "value": "ALL"}] + [{"label": m, "value": m} for m in municipios]
        return opts
    dff = df.clone()
    if isinstance(estado_expanded, list):
        dff = dff.filter(pl.col("estado").is_in(estado_expanded))
    else:
        dff = dff.filter(pl.col("estado") == estado_expanded)
    mun_list = make_unique_list(col_values(dff, "municipio")) if "municipio" in dff.columns else []
    return [{"label": "Todos", "value": "ALL"}] + [{"label": m, "value": m} for m in mun_list]

@app.callback(
    Output("filter-municipio", "value"),
    Input("filter-estado", "value"),
    State("filter-municipio", "value")
)
def reset_municipio_value(estado, current_value):
    estado_expanded = expand_all_filter(estado, estados)
    if not estado_expanded or (isinstance(estado_expanded, list) and len(estado_expanded) == 0):
        if not current_value:
            return current_value
        if isinstance(current_value, list):
            valid = [v for v in current_value if v == "ALL" or v in municipios]
            return valid if valid else []
        return current_value if (current_value == "ALL" or current_value in municipios) else []
    dff = df.clone()
    if isinstance(estado_expanded, list):
        dff = dff.filter(pl.col("estado").is_in(estado_expanded))
    else:
        dff = dff.filter(pl.col("estado") == estado_expanded)
    mun_list = make_unique_list(col_values(dff, "municipio")) if "municipio" in dff.columns else []
    if not current_value:
        return current_value
    if isinstance(current_value, list):
        if "ALL" in current_value:
            return ["ALL"]
        valid = [v for v in current_value if v in mun_list]
        return valid if valid else []
    return current_value if (current_value == "ALL" or current_value in mun_list) else []

# ---------- Callback para KPIs / gráficas / tabla ----------
@app.callback(
    Output("kpis-row", "children"),
    Output("graf-cultivo", "figure"),
    Output("graf-rendimiento", "figure"),
    Output("table", "data"),
    Input("filter-year", "value"),
    Input("filter-estado", "value"),
    Input("filter-cultivo", "value"),
    Input("filter-municipio", "value"),
    Input("filtro-text", "value"),
    Input("btn-reload", "n_clicks")
)
def update_all(year, estado, cultivo, municipio, text, _nclicks):
    dff = df.clone()
    estado_expanded = expand_all_filter(estado, estados)
    year_expanded = expand_all_filter(year, anos)
    cultivo_expanded = expand_all_filter(cultivo, cultivos)
    municipio_expanded = expand_all_filter(municipio, municipios)

    if year_expanded:
        try:
            if isinstance(year_expanded, list):
                dff = dff.filter(pl.col("año").is_in([int(y) for y in year_expanded]))
            else:
                dff = dff.filter(pl.col("año") == int(year_expanded))
        except Exception:
            pass
    if estado_expanded:
        if isinstance(estado_expanded, list):
            dff = dff.filter(pl.col("estado").is_in(estado_expanded))
        else:
            dff = dff.filter(pl.col("estado") == estado_expanded)
    if cultivo_expanded:
        if isinstance(cultivo_expanded, list):
            dff = dff.filter(pl.col("cultivo").is_in(cultivo_expanded))
        else:
            dff = dff.filter(pl.col("cultivo") == cultivo_expanded)
    if municipio_expanded:
        if isinstance(municipio_expanded, list):
            dff = dff.filter(pl.col("municipio").is_in(municipio_expanded))
        else:
            dff = dff.filter(pl.col("municipio") == municipio_expanded)
    if text and text.strip():
        q = text.strip().lower()
        concat = pl.concat_str([pl.col(c).cast(pl.Utf8) for c in dff.columns], separator="|")
        dff = dff.filter(concat.str.to_lowercase().str.contains(q))

    sup_sem_cols = [c for c in dff.columns if "sembr" in c]
    sup_cose_cols = [c for c in dff.columns if "cosech" in c]
    sup_sini_cols = [c for c in dff.columns if "siniestr" in c]

    def sum_columns(df_pl: pl.DataFrame, cols: list[str]):
        if not cols:
            return 0
        agg = df_pl.select([pl.col(c).sum().alias(c) for c in cols])
        vals = agg.row(0)
        return float(sum(v for v in vals if v is not None))

    sup_sem = sum_columns(dff, sup_sem_cols)
    sup_cose = sum_columns(dff, sup_cose_cols)
    sup_sini = sum_columns(dff, sup_sini_cols)

    ingreso = None
    if "ingreso_est" in dff.columns:
        ingreso = dff.select(pl.col("ingreso_est").sum().alias("s")).to_dicts()[0]["s"]
    rend_cols = [c for c in dff.columns if "rend" in c]
    if rend_cols:
        means = dff.select([pl.col(c).mean().alias(c) for c in rend_cols]).row(0)
        valid = [m for m in means if m is not None]
        rend_prom = float(sum(valid) / len(valid)) if valid else np.nan
    else:
        rend_prom = np.nan

    kpis = [
        make_kpi_card("Sup. sembrada (ha)", sup_sem or 0, icon="🌱"),
        make_kpi_card("Sup. cosechada (ha)", sup_cose or 0, icon="🌾"),
        make_kpi_card("Sup. siniestrada (ha)", sup_sini or 0, icon="⚠️"),
        make_kpi_card("Rendimiento promedio", rend_prom or 0, icon="📊"),
        make_kpi_card("Ingreso estimado", ingreso or 0, icon="💰")
    ]

    dark_template = {"layout": {"plot_bgcolor": "rgba(0,0,0,0)", "paper_bgcolor": "rgba(0,0,0,0)", "font": {"color": "#ffffff"}, "xaxis": {"gridcolor": "#2d3748","linecolor": "#2d3748","zerolinecolor": "#2d3748"}, "yaxis": {"gridcolor": "#2d3748","linecolor": "#2d3748","zerolinecolor": "#2d3748"}}}

    col_sem = next((c for c in dff.columns if "sembr" in c), None)
    if col_sem:
        bycult_pl = (
            dff.group_by("cultivo")
            .agg(pl.col(col_sem).sum().alias(col_sem))
            .sort(col_sem, descending=True)
            .head(15)
        )
        bycult = bycult_pl.to_pandas().sort_values(col_sem, ascending=False)
        fig1 = px.bar(bycult, x="cultivo", y=col_sem, color=col_sem, text=col_sem, color_continuous_scale="Viridis")
        fig1.update_traces(texttemplate='%{text:,.0f}', textposition='outside', textfont_color='#ffffff', marker_line_color='#2d3748', marker_line_width=1)
        fig1.update_layout(**dark_template["layout"], showlegend=False)
    else:
        fig1 = px.bar()
        fig1.update_layout(**dark_template["layout"])

    if "año" in dff.columns and any("rend" in c for c in dff.columns):
        rend_col = next((c for c in dff.columns if "rend" in c), None)
        line_pl = dff.group_by("año").agg(pl.col(rend_col).mean().alias(rend_col))
        line = line_pl.to_pandas()
        fig2 = px.line(line, x="año", y=rend_col, markers=True, color_discrete_sequence=['#3498db'])
        fig2.update_traces(line=dict(width=3), marker=dict(size=8))
        fig2.update_layout(**dark_template["layout"], showlegend=False)
    else:
        fig2 = px.line()
        fig2.update_layout(**dark_template["layout"])

    table_data = dff.to_dicts()
    return kpis, fig1, fig2, table_data

# ---------- Modal callback ----------
@app.callback(
    Output("modal", "is_open"),
    Output("modal-body", "children"),
    Input("graf-cultivo", "clickData"),
    Input("close-modal", "n_clicks"),
    State("modal", "is_open"),
    prevent_initial_call=True
)
def show_modal(clickData, close_clicks, is_open):
    ctx = callback_context
    if not ctx.triggered:
        return False, ""
    trig = ctx.triggered[0]["prop_id"].split(".")[0]
    if trig == "graf-cultivo" and clickData:
        crop = clickData["points"][0]["x"]
        dff = df.filter(pl.col("cultivo") == crop)
        dff_pd = dff.to_pandas()
        table = dash_table.DataTable(columns=[{"name": c, "id": c} for c in dff_pd.columns], data=dff_pd.to_dict("records"), page_size=10, style_table={"overflowX": "auto"}, sort_action="native")
        body = html.Div([html.H5(f"Detalle: {crop}"), table])
        return True, body
    return False, ""

if __name__ == "__main__":
    app.run(debug=True, port=8050)

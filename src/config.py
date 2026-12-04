from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_ROOT    = PROJECT_ROOT / "data"          # corregido: era PROJECT_ROOT.parent / "data"
OUTPUTS      = PROJECT_ROOT / "outputs"
TABLES       = OUTPUTS / "tables"

# ── Carpetas principales ──────────────────────────────────────────────────
TURISMO   = DATA_ROOT / "Turismo"
MIGRACION = DATA_ROOT / "Movimientos migratorios"
VIVIENDA  = DATA_ROOT / "Vivienda"

# ── Turismo / Hoteles ─────────────────────────────────────────────────────
HOTELES_DIR      = TURISMO / "Hoteles"
HOTELES_VIAJEROS = HOTELES_DIR / "Viajeros y pernoctaciones por comunidades autónomas y provincias.csv"
HOTELES_OFERTA   = HOTELES_DIR / "Establecimientos, plazas, grados de ocupación y personal empleado por comunidades autónomas y provincias.csv"

# ── Turismo / Apartamentos turísticos ────────────────────────────────────
APART_DIR           = TURISMO / "Apartamentos turisticos"
APART_VIAJEROS_CCAA = APART_DIR / "Viajeros y pernoctaciones por comunidades autónomas.csv"
APART_VIAJEROS_PROV = APART_DIR / "Viajeros y pernoctaciones por provincias.csv"
APART_OFERTA_CCAA   = APART_DIR / "Apartamentos, plazas, grados de ocupación y personal empleado por comunidades autónomas.csv"

# ── Turismo / EGATUR (Encuesta de Gasto Turístico) ────────────────────────
EGATUR_DIR            = TURISMO / "Encuesta de gasto turístico. Egatur"
EGATUR_GASTO_CCAA     = EGATUR_DIR / "Gasto de los turistas internacionales según comunidad autónoma de destino principal.csv"
EGATUR_GASTO_PAIS     = EGATUR_DIR / "Gasto de los turistas internacionales según país de residencia.csv"
EGATUR_GASTO_MOTIVO   = EGATUR_DIR / "Gasto de los turistas internacionales según motivo principal del viaje.csv"
EGATUR_GASTO_ALOJAM   = EGATUR_DIR / "Gasto de los turistas internacionales según tipo de alojamiento principal.csv"
EGATUR_GASTO_PARTIDAS = EGATUR_DIR / "Gasto de los turistas internacionales según partidas de gasto.csv"
EGATUR_ETAPAS_CCAA    = EGATUR_DIR / "Número de etapas de los viajes y pernoctaciones según comunidad autónoma.csv"

# ── Turismo / Indicadores integrados ─────────────────────────────────────
VIV_TURISTICAS_PROV = TURISMO / "Viviendas turísticas, plazas y plazas por vivienda turística. Total nacional, comunidades autónomas y provincias.csv"
GASTO_CCAA_PAIS     = TURISMO / "Gasto en destino según comunidad autónoma y país de residencia.csv"
PERNOC_TODOS_CCAA   = TURISMO / "Pernoctaciones por residencia del viajero. Nacional y comunidades autónomas.csv"

# ── Migración / Series anuales EMCR (2021-2024) ───────────────────────────
SALDOS_CCAA             = MIGRACION / "Saldos por comunidad autónoma, año, sexo, edad , país de nacimiento y tipo de saldo.csv"
SALDOS_PROV             = MIGRACION / "Saldos por provincia, año, sexo, edad, país de nacimiento y tipo de saldo.csv"
MIGRACION_INTERAUTON_OD = MIGRACION / "Migraciones interautonómicas por año, sexo y comunidad autónoma de procedencia y destino.csv"
MIGRACION_INTERPROV_OD  = MIGRACION / "Migraciones interprovinciales por año, sexo y provincia de procedencia y destino.csv"

# ── Migración / Serie semestral larga (2008-2022, nivel provincial/CCAA) ──
SALDO_EXT_PROV_SEM  = MIGRACION / "Saldo migratorio con el extranjero por provincia, semestre, sexo, grupo de edad y país de nacimiento.csv"
SALDO_INT_CCAA_SEM  = MIGRACION / "Saldo migratorio interautonómico por semestre, comunidad autónoma, sexo, grupo de edad y país de nacimiento.csv"

# ── Migración / Microdatos EMCR trimestrales (ZIP, 2021-2024) ────────────
MICRODATOS_DIR = MIGRACION

# ── Vivienda ──────────────────────────────────────────────────────────────
IPV_CCAA         = VIVIENDA / "Índices nacionales y por comunidades autónomas general y por tamaño de la vivienda.csv"
IPV_CCAA_TRIM    = VIVIENDA / "Índices por CCAA general, vivienda nueva y de segunda mano.csv"
IPV_PROV         = VIVIENDA / "Índices provinciales general y por tamaño de la vivienda.csv"
VALOR_TASADO_XLS = VIVIENDA / "Valor tasado de vivienda libre.XLS"

# ── Outputs derivados ─────────────────────────────────────────────────────
PANEL_PAIS_CCAA = TABLES / "panel_pais_ccaa.parquet"

# ── Parámetros de lectura INE ─────────────────────────────────────────────
CSV_SEP = ";"
CSV_ENC = "utf-8-sig"

# ── Período analítico ─────────────────────────────────────────────────────
YEAR_START  = 2016
YEAR_END    = 2024
COVID_YEARS = [2020, 2021]

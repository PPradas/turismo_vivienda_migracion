"""
Funciones de carga de datos INE.
Todos los CSV usan ; como separador y UTF-8 con BOM.
Los XLS son Excel binario antiguo (xlrd).
"""
import re
import pandas as pd
from pathlib import Path


# ── Helpers de parsing INE ────────────────────────────────────────────────

def _strip_code(name) -> str | None:
    """Elimina el prefijo numérico del INE ('01 Andalucía' → 'Andalucía'). Devuelve None para nulos."""
    if pd.isna(name):
        return None
    s = str(name).strip()
    return re.sub(r"^\d{2}\s+", "", s) or None


def parse_ine_period(serie: pd.Series) -> pd.Series:
    """
    Convierte strings de periodo INE a pd.Period mensual.
    Formatos: '2026M06', '2022S1', '2024', '2026T1'.
    """
    def _convert(s: str) -> pd.Period:
        s = str(s).strip()
        m = re.match(r"^(\d{4})M(\d{1,2})$", s)
        if m:
            return pd.Period(year=int(m.group(1)), month=int(m.group(2)), freq="M")
        m = re.match(r"^(\d{4})S([12])$", s)
        if m:
            mes = 1 if m.group(2) == "1" else 7
            return pd.Period(year=int(m.group(1)), month=mes, freq="M")
        m = re.match(r"^(\d{4})T([1-4])$", s)
        if m:
            mes = (int(m.group(2)) - 1) * 3 + 1
            return pd.Period(year=int(m.group(1)), month=mes, freq="M")
        m = re.match(r"^(\d{4})$", s)
        if m:
            return pd.Period(year=int(m.group(1)), month=1, freq="M")
        return pd.NaT
    return serie.map(_convert)


def parse_ine_number(serie: pd.Series) -> pd.Series:
    """Convierte strings numéricos INE (punto-miles, coma-decimal) a float."""
    return (
        serie.astype(str)
        .str.replace(".", "", regex=False)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"..": pd.NA, "": pd.NA})
        .astype(float)
    )


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    defaults = dict(sep=";", encoding="utf-8-sig", dtype=str, na_values=[".."])
    defaults.update(kwargs)
    try:
        return pd.read_csv(path, **defaults)
    except FileNotFoundError:
        # Some files downloaded on Windows have NFD-encoded filenames on NTFS.
        # The \\?\ long-path prefix bypasses Win32 normalization quirks and lets
        # Python open the file correctly regardless of NFC/NFD storage form.
        import os
        stem = path.name[:20]
        for entry in os.scandir(str(path.parent)):
            if stem in entry.name:
                long_path = "\\\\?\\" + os.path.abspath(entry.path)
                return pd.read_csv(long_path, **defaults)
        raise


# ── Turismo / Hoteles ─────────────────────────────────────────────────────

def load_hoteles_viajeros(path: Path) -> pd.DataFrame:
    """
    Viajeros y pernoctaciones hoteleras por CCAA y provincia (mensual).
    Resultado: ccaa, provincia, indicador, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "provincia", "indicador", "res_1", "res_2", "periodo", "valor"]
    df = df[df["res_1"] == "Total"].copy()
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "provincia", "indicador", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


def load_hoteles_oferta(path: Path) -> pd.DataFrame:
    """
    Establecimientos, plazas, grado ocupación y personal por CCAA y provincia (mensual).
    Resultado: ccaa, provincia, indicador, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "provincia", "indicador", "periodo", "valor"]
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "provincia", "indicador", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


# ── Turismo / Apartamentos turísticos ────────────────────────────────────

def load_apartamentos_viajeros_ccaa(path: Path) -> pd.DataFrame:
    """
    Viajeros y pernoctaciones en apartamentos por CCAA (mensual).
    Resultado: ccaa, indicador, residencia, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "indicador", "res_1", "res_2", "periodo", "valor"]
    df = df[df["res_1"] == "Total"].copy()
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "indicador", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


def load_apartamentos_viajeros_prov(path: Path) -> pd.DataFrame:
    """
    Viajeros y pernoctaciones en apartamentos por provincia (mensual).
    Resultado: ccaa, provincia, indicador, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "provincia", "indicador", "res_1", "res_2", "periodo", "valor"]
    df = df[df["res_1"] == "Total"].copy()
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "provincia", "indicador", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


def load_apartamentos_oferta(path: Path) -> pd.DataFrame:
    """
    Apartamentos, plazas, ocupación y personal por CCAA (mensual).
    Resultado: ccaa, indicador, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "indicador", "periodo", "valor"]
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "indicador", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


# ── Turismo / Viviendas turísticas ────────────────────────────────────────

def load_viviendas_turisticas(path: Path) -> pd.DataFrame:
    """
    Viviendas turísticas, plazas y plazas/vivienda por CCAA y provincia (semestral).
    Resultado: ccaa, provincia, indicador, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "provincia", "indicador", "periodo", "valor"]
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "provincia", "indicador", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


# ── Turismo / Gasto e indicadores integrados ──────────────────────────────

def load_gasto_turistico_ccaa_pais(path: Path) -> pd.DataFrame:
    """
    Gasto en destino por CCAA y país de residencia (trimestral, 2018-2026).
    Resultado: ccaa, pais_residencia, periodo, año, trimestre, valor_eur
    """
    df = _read_csv(path)
    df.columns = ["ccaa", "pais_residencia", "periodo", "valor"]
    df["valor"] = parse_ine_number(df["valor"])
    df["año"] = df["periodo"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    df["trimestre"] = df["periodo"].str.extract(r"T(\d)").astype(float).astype("Int64")
    return df[["ccaa", "pais_residencia", "periodo", "año", "trimestre", "valor"]].dropna(subset=["valor"])


def load_pernoctaciones_todos(path: Path) -> pd.DataFrame:
    """
    Pernoctaciones en todos los alojamientos por CCAA (mensual, 2018-2026).
    Resultado: ccaa, residencia, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "residencia", "periodo", "valor"]
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "residencia", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


# ── Turismo / EGATUR ──────────────────────────────────────────────────────

def load_egatur_gasto_ccaa(path: Path) -> pd.DataFrame:
    """
    Gasto de turistas internacionales por CCAA de destino (mensual, 2015-2026).
    Resultado: ccaa, concepto, tipo_dato, periodo, año, mes, valor
    """
    df = _read_csv(path)
    df.columns = ["ccaa", "concepto", "tipo_dato", "periodo", "valor"]
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["mes"] = df["periodo_p"].apply(lambda p: p.month if p is not pd.NaT else None)
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "concepto", "tipo_dato", "periodo", "año", "mes", "valor"]].dropna(subset=["valor"])


# ── Migración / Series anuales EMCR ──────────────────────────────────────

def load_saldos_migratorios(path: Path) -> pd.DataFrame:
    """
    Saldos migratorios anuales por territorio (CCAA o provincia), sexo, edad,
    país de nacimiento y tipo de saldo (exterior / interior / total).
    Serie EMCR, cubre 2021-2024.
    Los nombres de territorio vienen con prefijo numérico INE ('01 Andalucía');
    se normaliza a nombre limpio.
    Resultado: territorio, tipo_saldo, año, valor
    """
    df = _read_csv(path)
    # El primer campo puede ser 'Comunidades y Ciudades Autónomas' o 'Provincias'
    geo_col = [c for c in df.columns if c not in ("Total Nacional",)][0]
    df.columns = ["total_nac", "territorio", "edad", "sexo", "pais_nac", "tipo_saldo", "periodo", "valor"]
    df = df[
        (df["sexo"] == "Ambos sexos") &
        (df["edad"] == "Total") &
        (df["pais_nac"] == "Total") &
        df["territorio"].notna() & (df["territorio"] != "")
    ].copy()
    df["territorio"] = df["territorio"].apply(_strip_code)
    df["año"] = df["periodo"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    df["valor"] = parse_ine_number(df["valor"])
    return df[["territorio", "tipo_saldo", "año", "valor"]].dropna(subset=["valor"])


def load_migracion_od(path: Path, geo_col: str = "ccaa") -> pd.DataFrame:
    """
    Matriz origen-destino de migraciones interautonómicas o interprovinciales (anual).
    Resultado: origen, destino, año, valor (ambos sexos, total)
    """
    df = _read_csv(path)
    # Estructura: total_nac, geo_origen, geo_destino, sexo, periodo, total
    df.columns = ["total_nac", "origen", "destino", "sexo", "periodo", "valor"]
    df = df[df["sexo"] == "Ambos sexos"].copy()
    df["origen"]  = df["origen"].apply(_strip_code)
    df["destino"] = df["destino"].apply(_strip_code)
    df["año"] = df["periodo"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    df["valor"] = parse_ine_number(df["valor"])
    return df[["origen", "destino", "año", "valor"]].dropna(subset=["valor"])


# ── Migración / Serie semestral larga ────────────────────────────────────

def load_saldo_ext_prov_semestral(path: Path) -> pd.DataFrame:
    """
    Saldo migratorio con el extranjero por provincia, semestre (2008-2022).
    Filtra total (ambos sexos, todas edades, todos países).
    Resultado: provincia, periodo, año, semestre, valor
    """
    df = _read_csv(path)
    df.columns = ["provincia", "sexo", "pais_nac", "grupo_edad", "periodo", "valor"]
    df = df[
        (df["sexo"] == "Ambos sexos") &
        (df["pais_nac"] == "Total") &
        (df["grupo_edad"] == "Total")
    ].copy()
    df["año"] = df["periodo"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    df["semestre"] = df["periodo"].str.extract(r"S([12])").astype(float).astype("Int64")
    df["valor"] = parse_ine_number(df["valor"])
    return df[["provincia", "periodo", "año", "semestre", "valor"]].dropna(subset=["valor"])


def load_saldo_int_ccaa_semestral(path: Path) -> pd.DataFrame:
    """
    Saldo migratorio interior (interautonómico) por CCAA, semestre (2008-2022S1).
    Filtra total (ambos sexos, todas edades, todos países).
    Resultado: ccaa, periodo, año, semestre, valor
    """
    df = _read_csv(path)
    df.columns = ["ccaa", "sexo", "grupo_edad", "pais_nac", "periodo", "valor"]
    df = df[
        (df["sexo"] == "Ambos sexos") &
        (df["grupo_edad"] == "Total") &
        (df["pais_nac"] == "Total")
    ].copy()
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["año"] = df["periodo"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    df["semestre"] = df["periodo"].str.extract(r"S([12])").astype(float).astype("Int64")
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "periodo", "año", "semestre", "valor"]].dropna(subset=["valor"])


# ── Vivienda ──────────────────────────────────────────────────────────────

def load_ipv_ccaa(path: Path) -> pd.DataFrame:
    """
    IPV anual por CCAA, índice general (base 2015=100).
    Resultado: ccaa, periodo, año, ipv
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "tamaño", "tipo_dato", "periodo", "valor"]
    df = df[
        (df["tamaño"] == "Total") &
        (df["tipo_dato"] == "Índice")
    ].copy()
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df = df[df["ccaa"].notna() & (df["ccaa"] != "")].copy()
    df["año"] = df["periodo"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "periodo", "año", "valor"]].dropna(subset=["valor"]).rename(columns={"valor": "ipv"})


def load_ipv_ccaa_trimestral(path: Path) -> pd.DataFrame:
    """
    IPV trimestral por CCAA: general, nueva y segunda mano (2007T1-2026T1).
    Resultado: ccaa, tipo_vivienda, tipo_dato, periodo, año, trimestre, valor
    """
    df = _read_csv(path)
    df.columns = ["total_nac", "ccaa", "tipo_vivienda", "tipo_dato", "periodo", "valor"]
    df["ccaa"] = df["ccaa"].apply(_strip_code)
    df["periodo_p"] = parse_ine_period(df["periodo"])
    df["año"] = df["periodo_p"].apply(lambda p: p.year if p is not pd.NaT else None)
    df["trimestre"] = df["periodo"].str.extract(r"T(\d)").astype(float).astype("Int64")
    df["valor"] = parse_ine_number(df["valor"])
    return df[["ccaa", "tipo_vivienda", "tipo_dato", "periodo", "año", "trimestre", "valor"]].dropna(subset=["valor"])


def load_ipv_provincias(path: Path) -> pd.DataFrame:
    """IPV anual por provincia, índice general."""
    df = _read_csv(path)
    df.columns = ["total_nac", "provincia", "tamaño", "tipo_dato", "periodo", "valor"]
    df = df[
        (df["tamaño"] == "Total") &
        (df["tipo_dato"] == "Índice")
    ].copy()
    df["año"] = df["periodo"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    df["valor"] = parse_ine_number(df["valor"])
    return df[["provincia", "periodo", "año", "valor"]].dropna(subset=["valor"]).rename(columns={"valor": "ipv"})


def load_valor_tasado_xls(path: Path) -> pd.DataFrame:
    """
    Valor tasado de vivienda libre (€/m²) por CCAA y provincia, trimestral.
    Requiere xlrd instalado.
    """
    df = pd.read_excel(path, engine="xlrd", dtype=str)
    return df


# ── Migración / Microdatos EMCR por país de nacimiento ───────────────────

PROV_CODE_TO_CCAA = {
    1: "País Vasco",          2: "Castilla - La Mancha",    3: "Comunitat Valenciana",
    4: "Andalucía",           5: "Castilla y León",          6: "Extremadura",
    7: "Balears, Illes",      8: "Cataluña",                 9: "Castilla y León",
    10: "Extremadura",        11: "Andalucía",               12: "Comunitat Valenciana",
    13: "Castilla - La Mancha", 14: "Andalucía",             15: "Galicia",
    16: "Castilla - La Mancha", 17: "Cataluña",              18: "Andalucía",
    19: "Castilla - La Mancha", 20: "País Vasco",            21: "Andalucía",
    22: "Aragón",             23: "Andalucía",               24: "Castilla y León",
    25: "Cataluña",           26: "Rioja, La",               27: "Galicia",
    28: "Madrid, Comunidad de", 29: "Andalucía",             30: "Murcia, Región de",
    31: "Navarra, Comunidad Foral de", 32: "Galicia",        33: "Asturias, Principado de",
    34: "Castilla y León",    35: "Canarias",                36: "Galicia",
    37: "Castilla y León",    38: "Canarias",                39: "Cantabria",
    40: "Castilla y León",    41: "Andalucía",               42: "Castilla y León",
    43: "Cataluña",           44: "Aragón",                  45: "Castilla - La Mancha",
    46: "Comunitat Valenciana", 47: "Castilla y León",       48: "País Vasco",
    49: "Castilla y León",    50: "Aragón",                  51: "Ceuta",
    52: "Melilla",
}

PAIS_CODE_TO_NAME = {
    103: "Bélgica",       104: "Bulgaria",          107: "Dinamarca",
    108: "España",        109: "Finlandia",         110: "Francia",
    113: "Irlanda",       115: "Italia",            120: "Noruega",
    121: "Países Bajos",  122: "Polonia",           123: "Portugal",
    125: "Reino Unido",   126: "Alemania",          128: "Rumanía",
    131: "Suecia",        132: "Suiza",             135: "Ucrania",
    137: "Moldavia",      142: "Lituania",          154: "Rusia",
    198: "Otros UE",      199: "Otros Europa",
    203: "Argelia",       216: "Gambia",            217: "Ghana",
    218: "Guinea",        220: "Guinea Ecuatorial", 227: "Mali",
    228: "Marruecos",     230: "Mauritania",        234: "Nigeria",
    239: "Senegal",       299: "Otros África",
    301: "Canadá",        302: "Estados Unidos",    303: "México",
    315: "Cuba",          321: "Honduras",          323: "Nicaragua",
    326: "Rep. Dominicana", 340: "Argentina",       341: "Bolivia",
    342: "Brasil",        343: "Colombia",          344: "Chile",
    345: "Ecuador",       347: "Paraguay",          348: "Perú",
    350: "Uruguay",       351: "Venezuela",
    398: "Otros Sudamérica", 399: "Otros C. América y Caribe",
    404: "Bangladesh",    407: "China",             409: "Filipinas",
    410: "India",         426: "Pakistán",          499: "Otros Asia",
    599: "Oceanía",       555: "Apátridas",
}


def load_emcr_inmigracion_pais_ccaa(zip_dir: Path) -> pd.DataFrame:
    """
    Agrega microdatos EMCR (ZIP, 2021-2024) a panel CCAA × año × país de nacimiento.
    Solo inmigraciones exteriores (TIPO_MIGR == 'IE'), nacidos en el extranjero (PAIS_NACIM != 108).
    Resultado: ccaa, año, pais_nacim, inmigracion
    """
    import zipfile

    frames = []
    for year in range(2021, 2025):
        zpath = zip_dir / f"datos_{year}.zip"
        if not zpath.exists():
            continue
        with zipfile.ZipFile(zpath) as z:
            with z.open(f"CSV/EMCR_{year}.tab") as f:
                chunks = []
                for chunk in pd.read_csv(
                    f, sep="\t", encoding="latin-1",
                    chunksize=200_000,
                    usecols=["TIPO_MIGR", "PAIS_NACIM", "PROVDEST"],
                ):
                    chunk["PAIS_NACIM"] = pd.to_numeric(chunk["PAIS_NACIM"], errors="coerce")
                    chunk["PROVDEST"]   = pd.to_numeric(chunk["PROVDEST"],   errors="coerce")
                    ie = chunk[
                        (chunk["TIPO_MIGR"] == "IE") &
                        chunk["PROVDEST"].notna() &
                        chunk["PAIS_NACIM"].notna() &
                        (chunk["PAIS_NACIM"] != 108)
                    ].copy()
                    if len(ie):
                        chunks.append(ie[["PAIS_NACIM", "PROVDEST"]])
                if chunks:
                    df_yr = pd.concat(chunks, ignore_index=True)
                    df_yr["año"] = year
                    frames.append(df_yr)

    if not frames:
        return pd.DataFrame(columns=["ccaa", "año", "pais_nacim", "inmigracion"])

    df = pd.concat(frames, ignore_index=True)
    df["PROVDEST"]  = df["PROVDEST"].astype(int)
    df["PAIS_NACIM"] = df["PAIS_NACIM"].astype(int)
    df["ccaa"]       = df["PROVDEST"].map(PROV_CODE_TO_CCAA)
    df["pais_nacim"] = df["PAIS_NACIM"].map(PAIS_CODE_TO_NAME)

    return (
        df[df["ccaa"].notna() & df["pais_nacim"].notna()]
        .groupby(["ccaa", "año", "pais_nacim"])
        .size()
        .reset_index(name="inmigracion")
    )

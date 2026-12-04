# Turismo, Inmigración y Vivienda en España: Análisis de Flujos y su Impacto sobre el Mercado Residencial para la Toma de Decisiones

## 1. Propósito

España enfrenta simultáneamente cerca de 94 millones de llegadas turísticas anuales y saldos migratorios récord, en un contexto de grave crisis de vivienda. Ambos fenómenos presionan el mercado residencial en la misma dirección: el turismo reduce la oferta de alquiler al desviar inmuebles al uso vacacional; la inmigración incrementa la demanda. Sin embargo, no existe una herramienta integrada que permita monitorizar y anticipar estas dinámicas de forma conjunta.

El objetivo de este proyecto es analizar la relación entre los flujos turísticos y migratorios y su impacto sobre el mercado de la vivienda en España, caracterizando los patrones estructurales que dominan este fenómeno en distintos tipos de territorio, con una metodología reproducible útil para investigadores y gestores públicos.

## 2. Enfoque metodológico

En algunos territorios, el turismo, la inmigración y los precios de la vivienda son fenómenos que se mueven de forma conjunta y reforzada. Este trabajo parte de esa observación y busca entender cómo se relacionan esos tres elementos (capturar la estructura de interdependencia entre ellos).

Para estructurar el análisis usaremos un punto de referencia: un patrón canónico en el que los tres (los precios de vivienda, la afluencia turística y la afluencia migratoria) crecen juntos en el mismo territorio al mismo tiempo. La utilidad analítica de este patrón no reside en que todos los territorios lo cumplan, sino precisamente en que permite medir y caracterizar las desviaciones sobre él.

Las hipótesis que guían el proyecto son:
- H1. La concentración de vivienda turística ejerce una presión al alza sobre los precios de alquiler y las tasaciones por encima de la media, reduciendo la oferta residencial disponible.
- H2. Los flujos turísticos e inmigratorios hacia un mismo territorio están correlacionados positivamente: los destinos turísticos consolidados actúan como polos de atracción migratoria sostenida.
- H3. Existe inercia o efecto "llamada" en los flujos migratorios: la presencia previa de una comunidad de origen acelera nuevas llegadas del mismo origen en el mismo territorio.

Comparar cada territorio con ese patrón canónico nos permitirá hacer un mapa estructural del fenómeno en España, proyectado sobre distintos tipos de destino: zonas de costa, interior, grandes ciudades y áreas metropolitanas.

La identificación de patrones territoriales y su variabilidad tiene pleno valor analítico e implica, por sí misma, el contraste de las hipótesis planteadas: los territorios que se ajustan al patrón canónico confirman H2; las zonas donde el precio sube desproporcionadamente con alta concentración turística ilustran H1; los focos de llegada migratoria continuada a destinos consolidados apuntan a H3 (aunque habría que incluir el origen migratorio).

La posible extensión del trabajo hacia modelos predictivos quedará condicionada a la calidad y completitud de la fase descriptiva.

## 3. Datos necesarios

El enfoque metodológico descrito requiere datos que permitan ver, para cada unidad territorial y período, la evolución simultánea de los tres elementos del patrón canónico: flujos turísticos, flujos migratorios y precios de vivienda.

Para contrastar las diferentes hipótesis:
- H1: se necesitan datos de concentración de alojamiento turístico a nivel territorial, cruzados con indicadores de precio de alquiler y tasación.
- H2: se necesita la evolución conjunta de llegadas turísticas y saldos migratorios por territorio.
- H3: se necesitan flujos migratorios con información de origen, suficientemente desagregados geográfica y temporalmente para detectar dinámicas de acumulación comunitaria.

La granularidad geográfica mínima necesaria es la provincial; la temporal, al menos anual (aunque se priorizará mensual o trimestral para enriquecer el análisis). La cobertura debe abarcar el período previo a la pandemia, la ruptura de 2020-2021 y la recuperación posterior, para poder evaluar la reconfiguración de los patrones estructurales.

## 4. Técnicas

La ejecución del análisis descrito se apoyará en las siguientes técnicas:
1. Integración y preparación de datos (ETL): construcción de un panel longitudinal provincial y autonómico que combine las series de turismo, migración y vivienda, con tratamiento específico de la ruptura estructural de la pandemia (2020-2021).
2. Análisis exploratorio (EDA): caracterización de la evolución temporal y la distribución geográfica de los tres fenómenos, con atención a perfiles de origen, estacionalidad y concentración territorial.
3. Clustering geográfico: identificación de tipologías de territorio en función de su comportamiento conjunto respecto al patrón canónico, proyectadas sobre los tipos de destino (costa, interior, ciudad, etc.).
4. Modelos de panel de datos y series temporales: cuantificación de las asociaciones entre variables y contraste estadístico de las hipótesis.
5. Visualización: mapas y gráficos de síntesis que permitan comunicar los patrones identificados a perfiles no técnicos.

## 5. Fuentes de datos

El análisis utiliza datos oficiales del INE con cobertura 2016-2024 a nivel de comunidad autónoma:

- **Turismo**: Encuesta de Ocupación Hotelera (EOH) — viajeros y pernoctaciones por CCAA; Encuesta de Ocupación en Apartamentos Turísticos (EOAT) — viajeros y pernoctaciones por CCAA; Estadística de Viviendas Turísticas (EVT) — stock de viviendas turísticas registradas por CCAA y provincia (disponible desde 2020).
- **Migración**: Estadística de Migraciones en Continuo Renovado (EMCR) — saldos migratorios exteriores anuales por CCAA (2021-2024); Serie semestral de saldo migratorio con el extranjero por provincia (2016-2020), agregada a nivel CCAA; Microdatos anonimizados EMCR (2021-2024) para análisis por país de nacimiento.
- **Vivienda**: Índice de Precios de Vivienda (IPV) — índices nacionales y por CCAA, base 2015=100.

## 6. Limitaciones principales

- Periodicidad dispar: datos turísticos mensuales vs. migratorios semestrales/anuales.
- Ruptura por COVID (2020-2021): requiere tratamiento específico como anomalía estructural.
- Granularidad geográfica heterogénea: algunos datos de vivienda solo alcanzan nivel provincial.
- Causalidad vs. correlación: el TFM identificará relaciones estadísticas, sin pretender establecer causalidad.
- No completitud en datos de alojamientos turísticos: solo se tienen en cuenta hoteles y apartamentos turísticos (campings, albergues u otro tipo de alojamientos no están representados). Tampoco aparecerán alojamientos turísticos no declarados en fuentes oficiales.
- Viviendas turísticas: la EVT solo está disponible desde 2020, lo que limita el análisis de H1 al período 2020-2024.

## 7. Estructura de la aplicación

La app Streamlit está organizada en cuatro páginas:

| Página | Descripción |
|---|---|
| **Overview** | Resumen nacional con KPIs, evolución conjunta de los tres fenómenos y detalle por dimensión (turismo, inmigración, vivienda) |
| **Por CCAA** | Explorador interactivo por comunidad autónoma: patrón canónico triple eje, comparativa y tabla de datos |
| **Por Tipología · Clustering** | Tipologías de territorio identificadas por K-Means; mapa coroplético; análisis de clustering (codo, silhouette, dendrograma, PCA 2D); configuración persistente de grupos |
| **Hipótesis** | Contraste estadístico de H1, H2 y H3 mediante modelos de panel con efectos fijos (PanelOLS, linearmodels); tablas de resultados y gráfico de estadísticos t |

## 8. Instalación y ejecución

### Requisitos previos
- Python 3.11
- Conda (recomendado) o pip

### Con Conda
```bash
conda env create -f environment.yml
conda activate tfm-turismo-vivienda
streamlit run app.py
```

### Con pip
```bash
pip install -r requirements.txt
streamlit run app.py
```

### En Windows (acceso directo)
Ejecutar el archivo `lanzar_app.bat`, que activa el entorno Conda y lanza la app automáticamente.

### Primera ejecución
La primera vez que se arranque la app, se construirá el panel de datos desde los CSV originales y se guardará en `outputs/tables/panel_ccaa.parquet` para acelerar sesiones posteriores. Esto puede tardar unos segundos.

El mapa de la página **Por Tipología** descarga automáticamente el GeoJSON de CCAA desde el servicio GISCO de Eurostat y lo guarda en `data/ccaa_nuts2.geojson` (requiere conexión a internet solo la primera vez).

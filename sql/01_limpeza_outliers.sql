-- Query 1: Auditoria e limpeza de valores faltantes e outliers (regras físicas + IQR)
-- Critério físico: tmax >= tmin, umidade em [0, 100], chuva/vento/radiação/et0 >= 0.
-- Critério estatístico (IQR): et0 fora de [Q1 - 1.5*IQR, Q3 + 1.5*IQR] é sinalizada para inspeção.

WITH stats_et0 AS (
    SELECT
        et0,
        ROW_NUMBER() OVER (ORDER BY et0) AS rn,
        COUNT(*) OVER () AS n
    FROM clima_diario
    WHERE et0 IS NOT NULL
),
quartis AS (
    SELECT
        MAX(CASE WHEN rn = CAST(0.25 * n AS INTEGER) THEN et0 END) AS q1,
        MAX(CASE WHEN rn = CAST(0.75 * n AS INTEGER) THEN et0 END) AS q3
    FROM stats_et0
),
limites AS (
    SELECT
        q1,
        q3,
        (q3 - q1) AS iqr,
        q1 - 1.5 * (q3 - q1) AS lim_inf_et0,
        q3 + 1.5 * (q3 - q1) AS lim_sup_et0
    FROM quartis
)
SELECT
    c.municipio,
    c.data,
    c.altitude_m,
    c.tmax,
    c.tmin,
    c.tmed,
    c.precipitacao,
    c.umidade_relativa,
    c.vento_max,
    c.radiacao,
    c.et0,
    CASE
        WHEN c.tmax IS NULL OR c.tmin IS NULL OR c.tmed IS NULL OR c.et0 IS NULL
             OR c.umidade_relativa IS NULL OR c.radiacao IS NULL OR c.vento_max IS NULL
            THEN 'FALTANTE'
        WHEN c.tmax < c.tmin OR c.umidade_relativa < 0 OR c.umidade_relativa > 100
             OR c.precipitacao < 0 OR c.et0 < 0 OR c.radiacao < 0 OR c.vento_max < 0
            THEN 'OUTLIER_FISICO'
        WHEN c.et0 < l.lim_inf_et0 OR c.et0 > l.lim_sup_et0
            THEN 'OUTLIER_IQR_ET0'
        ELSE 'OK'
    END AS status_qualidade
FROM clima_diario c
CROSS JOIN limites l
ORDER BY c.data, c.municipio;

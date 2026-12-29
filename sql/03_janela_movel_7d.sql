-- Query 3: Janela móvel de 7 dias por município (médias e acumulados sem vazamento futuro)

SELECT
    municipio,
    data,
    ROUND(tmed, 2) AS tmed_c,
    ROUND(precipitacao, 1) AS precipitacao_mm,
    ROUND(et0, 2) AS et0_mm,
    ROUND(
        AVG(tmed) OVER (
            PARTITION BY municipio
            ORDER BY data
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 2
    ) AS tmed_media_7d,
    ROUND(
        SUM(COALESCE(precipitacao, 0)) OVER (
            PARTITION BY municipio
            ORDER BY data
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 1
    ) AS precipitacao_acum_7d,
    ROUND(
        AVG(umidade_relativa) OVER (
            PARTITION BY municipio
            ORDER BY data
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 1
    ) AS umidade_media_7d,
    ROUND(
        AVG(et0) OVER (
            PARTITION BY municipio
            ORDER BY data
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ), 2
    ) AS et0_media_7d
FROM clima_diario
WHERE is_futuro = 0
ORDER BY municipio, data;

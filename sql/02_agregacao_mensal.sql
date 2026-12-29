-- Query 2: Agregação mensal por município (série histórica sem previsão futura)

SELECT
    municipio,
    SUBSTR(data, 1, 7) AS ano_mes,
    COUNT(*) AS dias_observados,
    ROUND(AVG(tmed), 2) AS tmed_media_c,
    ROUND(AVG(tmax - tmin), 2) AS amplitude_termica_media_c,
    ROUND(AVG(umidade_relativa), 1) AS umidade_media_pct,
    ROUND(SUM(COALESCE(precipitacao, 0)), 1) AS precipitacao_total_mm,
    SUM(CASE WHEN precipitacao >= 1.0 THEN 1 ELSE 0 END) AS dias_chuvosos,
    ROUND(AVG(et0), 2) AS et0_media_mm_dia,
    ROUND(SUM(et0), 1) AS et0_acumulada_mm
FROM clima_diario
WHERE is_futuro = 0
GROUP BY municipio, SUBSTR(data, 1, 7)
ORDER BY ano_mes, municipio;

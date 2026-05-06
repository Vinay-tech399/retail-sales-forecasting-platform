
-- Retail sales KPI and trend analysis
WITH daily_sales AS (
    SELECT
        date,
        store_region,
        category,
        SUM(sales) AS revenue,
        SUM(units_sold) AS units,
        AVG(promotion) AS promo_rate
    FROM retail_sales_data
    GROUP BY date, store_region, category
), monthly_growth AS (
    SELECT
        DATE_TRUNC('month', date) AS month,
        category,
        SUM(revenue) AS monthly_revenue,
        LAG(SUM(revenue)) OVER (PARTITION BY category ORDER BY DATE_TRUNC('month', date)) AS prior_month_revenue
    FROM daily_sales
    GROUP BY DATE_TRUNC('month', date), category
)
SELECT
    month,
    category,
    monthly_revenue,
    ROUND((monthly_revenue - prior_month_revenue) * 100.0 / NULLIF(prior_month_revenue, 0), 2) AS mom_growth_pct
FROM monthly_growth
ORDER BY month, category;

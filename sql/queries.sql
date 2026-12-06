
-- Q1: Revenue by Plan

SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS average_recharge,
    COUNT(DISTINCT s.subscriber_id) AS unique_subscribers

FROM recharges AS r

INNER JOIN subscribers AS s
    ON r.subscriber_id = s.subscriber_id

INNER JOIN plans AS p
    ON s.plan_id = p.plan_id

WHERE r.status = 'success'

GROUP BY p.plan_name

ORDER BY total_revenue DESC;


SELECT
    COUNT(*) AS subscribers_never_recharged,
    SUM(
        CASE
            WHEN s.tenure_months = 0 THEN 1
            ELSE 0
        END
    ) AS subscribers_with_zero_tenure

FROM subscribers AS s

LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'

WHERE r.recharge_id IS NULL;

SELECT
    s.subscriber_id,
    s.city,
    SUM(r.amount_inr) AS total

FROM subscribers AS s

INNER JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id

WHERE r.status = 'success'

GROUP BY
    s.subscriber_id,
    s.city;


-- Q3A: Rank subscribers within each city

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.subscriber_id,
        s.city
)

SELECT
    subscriber_id,
    city,
    total,

    RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS rank_position,

    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS dense_rank_position,

    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total DESC, subscriber_id
    ) AS row_number_position

FROM subscriber_totals
ORDER BY city, total DESC, subscriber_id;

-- Q3B: Count subscribers with rank 1 in each city

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.subscriber_id,
        s.city
),

ranked_subscribers AS (
    SELECT
        subscriber_id,
        city,
        total,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS rank_position
    FROM subscriber_totals
)

SELECT
    city,
    COUNT(*) AS subscribers_with_rank_1
FROM ranked_subscribers
WHERE rank_position = 1
GROUP BY city
ORDER BY city;


-- Q3C: First four ranked subscribers in Kolkata

WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total
    FROM subscribers AS s
    INNER JOIN recharges AS r
        ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY
        s.subscriber_id,
        s.city
)

SELECT
    subscriber_id,
    total,

    RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS rank_position,

    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total DESC
    ) AS dense_rank_position,

    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total DESC, subscriber_id
    ) AS row_number_position

FROM subscriber_totals

WHERE city = 'Kolkata'

ORDER BY total DESC, subscriber_id

LIMIT 4;


-- Q4: Running total for subscriber TP00010

SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,

    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total

FROM recharges

WHERE subscriber_id = 'TP00010'
  AND status = 'success'

ORDER BY recharge_date, recharge_id;


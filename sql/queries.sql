-- sql/queries.sql  --  Part A, task A5
-- Four queries on data/tataplay.db. Use only successful recharges unless a task says otherwise.
-- Each query starts with a line "-- Q1", "-- Q2" ... so that store_and_query.py can find it.

-- Q1 -- revenue by plan
SELECT p.plan_name,
       SUM(r.amount_inr)                AS revenue_inr,
       ROUND(AVG(r.amount_inr), 2)      AS avg_amount_inr,
       COUNT(DISTINCT r.subscriber_id)  AS subscribers
FROM recharges AS r
INNER JOIN subscribers AS s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans       AS p ON s.plan_id       = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY revenue_inr DESC;

-- Q2 -- subscribers who never successfully recharged
-- The status test is inside ON (not WHERE) so that subscribers with only failed or
-- pending recharges still appear, with an empty (NULL) recharge side.
SELECT s.subscriber_id, s.city, s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
       ON r.subscriber_id = s.subscriber_id
      AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3 -- ranking within a city
WITH totals AS (
    SELECT s.city, s.subscriber_id, SUM(r.amount_inr) AS total_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r ON r.subscriber_id = s.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.city, s.subscriber_id
)
SELECT city, subscriber_id, total_inr,
       RANK()       OVER (PARTITION BY city ORDER BY total_inr DESC) AS rank_no,
       DENSE_RANK() OVER (PARTITION BY city ORDER BY total_inr DESC) AS dense_rank_no,
       ROW_NUMBER() OVER (PARTITION BY city ORDER BY total_inr DESC, subscriber_id) AS row_no
FROM totals
ORDER BY city, total_inr DESC, subscriber_id;

-- Q4 -- running total for subscriber TP00010
SELECT recharge_id, recharge_date, amount_inr,
       SUM(amount_inr) OVER (ORDER BY recharge_date, recharge_id) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;

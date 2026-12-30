WITH first_order AS (
 SELECT *, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_date, transaction_id) AS rn
 FROM transactions
)
SELECT treatment, COUNT(*) AS users, AVG(risk) AS mean_risk, AVG(amount) AS mean_first_amount,
 AVG(pre_success) AS mean_pre_success
FROM first_order WHERE rn=1 GROUP BY treatment ORDER BY treatment;

WITH history AS (
 SELECT *, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_date, transaction_id) AS order_number,
 LAG(event_date) OVER (PARTITION BY user_id ORDER BY event_date, transaction_id) AS prior_date,
 COUNT(*) OVER (PARTITION BY user_id ORDER BY event_date RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING) AS attempts_previous_7d,
 AVG(chargeback) OVER (PARTITION BY user_id ORDER BY event_date RANGE BETWEEN INTERVAL 7 DAY PRECEDING AND INTERVAL 1 DAY PRECEDING) AS chargeback_rate_previous_7d
 FROM transactions
)
SELECT *, CASE WHEN treatment=1 THEN 1 ELSE 0 END AS blocked,
 CASE WHEN treatment=1 AND fraud=0 THEN 1 ELSE 0 END AS false_decline,
 CASE WHEN treatment=1 THEN 0 ELSE success*amount-chargeback*amount END AS realized_net_gmv
FROM history;

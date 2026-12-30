WITH per_user AS (
 SELECT user_id, treatment, COUNT(*) AS attempts, SUM(success) AS successes,
        SUM(amount * success) AS gmv, SUM(chargeback * amount) AS loss
 FROM transactions GROUP BY user_id, treatment
)
SELECT treatment, COUNT(*) AS users, SUM(attempts) AS attempts,
 SUM(successes) AS successes, SUM(successes)::DOUBLE / NULLIF(SUM(attempts), 0) AS success_rate,
 SUM(gmv) AS gmv, SUM(loss) AS chargeback_loss, SUM(gmv-loss) AS net_gmv
FROM per_user GROUP BY treatment ORDER BY treatment;

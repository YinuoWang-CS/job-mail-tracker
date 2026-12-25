-- 求职数据分析。每个查询前面有一行 -- name: 名字，程序按名字来找。

-- name: funnel
-- 漏斗：投了多少，有多少走到了每一步。
-- 走到面试的，不管现在是被拒还是录用，都算“走到过面试”
WITH s AS (SELECT * FROM application_status WHERE status <> 'todo')
SELECT 1 AS step, '已投递' AS stage, COUNT(*) AS n, 1.0 AS rate FROM s
UNION ALL
SELECT 2, '有回应', SUM(had_assessment OR had_interview OR had_offer OR status = 'rejection'),
       1.0 * SUM(had_assessment OR had_interview OR had_offer OR status = 'rejection') / MAX(COUNT(*), 1) FROM s
UNION ALL
SELECT 3, '测评或面试', SUM(had_assessment OR had_interview OR had_offer),
       1.0 * SUM(had_assessment OR had_interview OR had_offer) / MAX(COUNT(*), 1) FROM s
UNION ALL
SELECT 4, '面试', SUM(had_interview OR had_offer), 1.0 * SUM(had_interview OR had_offer) / MAX(COUNT(*), 1) FROM s
UNION ALL
SELECT 5, '录用', SUM(had_offer), 1.0 * SUM(had_offer) / MAX(COUNT(*), 1) FROM s
ORDER BY step;

-- name: waiting
-- 从投递到第一次有实质回应（测评、面试、录用、拒信），一般要等几天。
-- SQLite 没有中位数函数，用窗口函数排好序，再取中间的
WITH first_reply AS (
    SELECT s.application_id,
           (SELECT e.type FROM live_events e WHERE e.application_id = s.application_id AND e.type NOT IN ('applied', 'withdrawn')
            ORDER BY e.happened_at LIMIT 1) AS type,
           julianday((SELECT MIN(e.happened_at) FROM live_events e
                      WHERE e.application_id = s.application_id AND e.type NOT IN ('applied', 'withdrawn')))
             - julianday(s.applied_at) AS days
    FROM application_status s
),
ranked AS (
    SELECT type, days, ROW_NUMBER() OVER (PARTITION BY type ORDER BY days) AS i, COUNT(*) OVER (PARTITION BY type) AS n
    FROM first_reply WHERE type IS NOT NULL AND days >= 0
)
SELECT type, MAX(n) AS n, ROUND(AVG(CASE WHEN i IN ((n + 1) / 2, (n + 2) / 2) THEN days END), 1) AS median_days,
       ROUND(MAX(days), 1) AS max_days
FROM ranked GROUP BY type ORDER BY n DESC;

-- name: channels
-- 从哪里投，回应更多？样本太少的渠道不要下结论，所以把数量也列出来
SELECT CASE WHEN a.channel = '' THEN '没有写' ELSE a.channel END AS channel, COUNT(*) AS n,
       SUM(s.had_assessment OR s.had_interview OR s.had_offer) AS moved_on,
       ROUND(1.0 * SUM(s.had_assessment OR s.had_interview OR s.had_offer) / COUNT(*), 3) AS rate
FROM applications a JOIN application_status s ON s.application_id = a.id
WHERE s.status <> 'todo'
GROUP BY 1 ORDER BY n DESC, channel;

-- name: weeks
-- 每周投了几个
SELECT date(applied_at, 'weekday 0', '-6 days') AS week, COUNT(*) AS n
FROM application_status WHERE applied_at IS NOT NULL GROUP BY 1 ORDER BY 1;

-- name: quiet
-- 三十天没有消息的申请。可以考虑写信问一下，或者当作没有下文
SELECT a.id, c.name AS company, a.role, s.status, date(s.last_at) AS last_day,
       CAST(julianday('now') - julianday(s.last_at) AS INTEGER) AS days
FROM application_status s JOIN applications a ON a.id = s.application_id JOIN companies c ON c.id = a.company_id
WHERE s.status IN ('applied', 'assessment', 'interview') AND julianday('now') - julianday(s.last_at) >= 30
ORDER BY days DESC;

-- name: model
-- 人确认的时候，模型的第一个建议有多准
SELECT m.label AS suggested, COUNT(*) AS n, SUM(m.label = m.final_label) AS agreed
FROM emails m JOIN reviews r ON r.email_id = m.id WHERE r.status = 'done' GROUP BY 1 ORDER BY n DESC;

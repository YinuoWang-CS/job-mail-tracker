-- 求职记录数据库（SQLite）
-- 最重要的想法：不直接存“现在是什么状态”，只存“发生过什么事”（events）。
-- 状态由事件算出来。好处：邮件晚到、重复导入、改错了要撤销，状态都不会乱。

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS companies (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    created_at  TEXT NOT NULL
);

-- 同一家公司的其他写法。人确认过的会记在这里，下次就能自动认出来
CREATE TABLE IF NOT EXISTS company_names (
    name        TEXT PRIMARY KEY,
    company_id  INTEGER NOT NULL REFERENCES companies(id) ON DELETE CASCADE,
    source      TEXT NOT NULL CHECK (source IN ('table', 'alias', 'human'))
);

CREATE TABLE IF NOT EXISTS applications (
    id          INTEGER PRIMARY KEY,
    company_id  INTEGER NOT NULL REFERENCES companies(id),
    role        TEXT NOT NULL DEFAULT '',
    channel     TEXT NOT NULL DEFAULT '',        -- 从哪里投的：LinkedIn、官网、内推……
    url         TEXT NOT NULL DEFAULT '',
    note        TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_applications_company ON applications(company_id);

CREATE TABLE IF NOT EXISTS emails (
    id              INTEGER PRIMARY KEY,
    message_id      TEXT NOT NULL UNIQUE,        -- 邮件自带的编号。同一封导入两次，只会存一次
    thread          TEXT NOT NULL DEFAULT '',    -- 同一串来回的邮件，编号一样
    sent_at         TEXT NOT NULL,
    sender          TEXT NOT NULL DEFAULT '',
    subject         TEXT NOT NULL DEFAULT '',
    body            TEXT NOT NULL DEFAULT '',
    label           TEXT NOT NULL,               -- 模型认为的类别
    confidence      REAL NOT NULL,
    job             REAL NOT NULL,               -- 是求职进展的可能性。待确认的邮件按它排序
    reason          TEXT NOT NULL DEFAULT '',    -- 模型最看重的一句话
    company_guess   TEXT NOT NULL DEFAULT '',
    role_guess      TEXT NOT NULL DEFAULT '',
    decision        TEXT NOT NULL CHECK (decision IN ('auto', 'review', 'ignored')),
    final_label     TEXT                         -- 人确认或改过以后的类别
);
CREATE INDEX IF NOT EXISTS idx_emails_thread ON emails(thread);

-- 只增加，不修改，不删除。要撤销，就再加一条 undo
CREATE TABLE IF NOT EXISTS events (
    id              INTEGER PRIMARY KEY,
    application_id  INTEGER NOT NULL REFERENCES applications(id),
    type            TEXT NOT NULL CHECK (type IN ('applied', 'assessment', 'interview', 'offer', 'rejection', 'withdrawn', 'undo')),
    happened_at     TEXT NOT NULL,               -- 事情发生的时间（邮件的发送时间）
    recorded_at     TEXT NOT NULL,               -- 存进数据库的时间
    actor           TEXT NOT NULL CHECK (actor IN ('model', 'human', 'import')),
    email_id        INTEGER REFERENCES emails(id),
    undoes          INTEGER REFERENCES events(id),
    CHECK ((type = 'undo') = (undoes IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_events_application ON events(application_id);
-- 一封邮件对同一个申请，同一种事件只记一次
CREATE UNIQUE INDEX IF NOT EXISTS idx_events_once ON events(email_id, application_id, type) WHERE email_id IS NOT NULL AND type <> 'undo';

-- 用数据库本身保证：事件不能改，也不能删
CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events
BEGIN SELECT RAISE(ABORT, '事件只能增加，不能修改。要撤销请加一条 undo'); END;
CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events
BEGIN SELECT RAISE(ABORT, '事件只能增加，不能删除。要撤销请加一条 undo'); END;

-- 等人确认的邮件
CREATE TABLE IF NOT EXISTS reviews (
    id              INTEGER PRIMARY KEY,
    email_id        INTEGER NOT NULL UNIQUE REFERENCES emails(id),
    why             TEXT NOT NULL,               -- 为什么要人看
    candidates      TEXT NOT NULL DEFAULT '[]',  -- 可能是哪几个申请（JSON）
    status          TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'done')),
    created_at      TEXT NOT NULL,
    closed_at       TEXT
);

-- ============================================================ 视图

-- 有效的事件：没有被撤销的
CREATE VIEW IF NOT EXISTS live_events AS
SELECT e.*
FROM events e
WHERE e.type <> 'undo'
  AND NOT EXISTS (SELECT 1 FROM events u WHERE u.type = 'undo' AND u.undoes = e.id);

-- 每个申请现在的状态。规则：
--   1. 收到录用以后，除非后来又收到拒信，否则就是录用
--   2. 有拒信（而且后面没有新的进展）就是被拒
--   3. 其他情况，看走得最远的一步。这样晚到的“已收到申请”不会把“面试”改回去
CREATE VIEW IF NOT EXISTS application_status AS
WITH t AS (
    SELECT a.id AS application_id,
           MAX(CASE WHEN e.type = 'offer' THEN e.happened_at END)       AS offer_at,
           MAX(CASE WHEN e.type = 'rejection' THEN e.happened_at END)   AS rejection_at,
           MAX(CASE WHEN e.type = 'withdrawn' THEN e.happened_at END)   AS withdrawn_at,
           MAX(CASE WHEN e.type IN ('assessment', 'interview', 'offer') THEN e.happened_at END) AS progress_at,
           MIN(CASE WHEN e.type = 'applied' THEN e.happened_at END)     AS applied_at,
           MIN(e.happened_at)                                           AS first_at,
           MAX(e.happened_at)                                           AS last_at,
           MAX(e.type = 'interview')                                    AS had_interview,
           MAX(e.type = 'assessment')                                   AS had_assessment,
           COUNT(e.id)                                                  AS n_events
    FROM applications a LEFT JOIN live_events e ON e.application_id = a.id
    GROUP BY a.id
)
SELECT application_id,
       CASE
           WHEN n_events = 0 THEN 'todo'
           WHEN withdrawn_at IS NOT NULL AND withdrawn_at >= last_at THEN 'withdrawn'
           WHEN rejection_at IS NOT NULL AND rejection_at >= COALESCE(progress_at, '') THEN 'rejection'
           WHEN offer_at IS NOT NULL THEN 'offer'
           WHEN had_interview = 1 THEN 'interview'
           WHEN had_assessment = 1 THEN 'assessment'
           ELSE 'applied'
       END AS status,
       COALESCE(applied_at, first_at) AS applied_at,
       last_at,
       had_assessment = 1 AS had_assessment,
       had_interview = 1 AS had_interview,
       offer_at IS NOT NULL AS had_offer
FROM t;

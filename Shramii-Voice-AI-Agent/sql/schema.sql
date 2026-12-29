CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE customers (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  phone TEXT NOT NULL UNIQUE,
  language TEXT NOT NULL DEFAULT 'en' CHECK (language IN ('en','hi')),
  do_not_call BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE technicians (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE visits (
  id TEXT PRIMARY KEY,
  customer_id TEXT NOT NULL REFERENCES customers(id),
  service_date DATE NOT NULL,
  slot_start TIMESTAMPTZ NOT NULL,
  slot_end TIMESTAMPTZ NOT NULL,
  technician_id TEXT REFERENCES technicians(id),
  status TEXT NOT NULL CHECK(status IN
    ('booked','confirmed','cancelled','reschedule_pending','offered_from_waitlist','human_review')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  CHECK(slot_end > slot_start)
);

CREATE UNIQUE INDEX uq_active_technician_slot
  ON visits(technician_id, service_date, slot_start)
  WHERE technician_id IS NOT NULL
    AND status IN ('booked','confirmed','reschedule_pending','offered_from_waitlist','human_review');

CREATE TABLE waiting_list (
  id TEXT PRIMARY KEY,
  customer_id TEXT NOT NULL REFERENCES customers(id),
  service_date DATE NOT NULL,
  preferred_slot TEXT,
  priority INTEGER NOT NULL DEFAULT 100,
  status TEXT NOT NULL DEFAULT 'waiting'
    CHECK(status IN ('waiting','offered','accepted','declined','expired')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE call_responses (
  id BIGSERIAL PRIMARY KEY,
  visit_id TEXT NOT NULL REFERENCES visits(id),
  raw_response TEXT NOT NULL,
  language TEXT NOT NULL CHECK(language IN ('en','hi')),
  intent TEXT NOT NULL,
  decision TEXT,
  human_required BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE final_schedule (
  visit_id TEXT PRIMARY KEY REFERENCES visits(id),
  technician_id TEXT NOT NULL REFERENCES technicians(id),
  service_date DATE NOT NULL,
  slot_start TIMESTAMPTZ NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('confirmed','offered_from_waitlist'))
);
CREATE UNIQUE INDEX uq_final_schedule_active_slot
  ON final_schedule(technician_id, service_date, slot_start);

CREATE TABLE human_handoffs (
  id BIGSERIAL PRIMARY KEY,
  visit_id TEXT NOT NULL REFERENCES visits(id),
  category TEXT NOT NULL,
  reason TEXT NOT NULL,
  priority TEXT NOT NULL CHECK(priority IN ('urgent','normal')),
  status TEXT NOT NULL DEFAULT 'open' CHECK(status IN ('open','in_progress','resolved')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE VIEW contactable_customers AS
  SELECT * FROM customers WHERE do_not_call = FALSE;

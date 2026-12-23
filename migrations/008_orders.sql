CREATE TABLE IF NOT EXISTS orders (
    order_id INT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    restaurant TEXT NOT NULL,
    items JSONB NOT NULL DEFAULT '[]'::jsonb,
    amount_inr NUMERIC(12, 2) NOT NULL CHECK (amount_inr >= 0),
    status TEXT NOT NULL CHECK (status IN ('delivered', 'late', 'damaged', 'cancelled')),
    promised_at TIMESTAMPTZ NOT NULL,
    delivered_at TIMESTAMPTZ,
    refunded BOOLEAN NOT NULL DEFAULT FALSE,
    refund_inr NUMERIC(12, 2) NOT NULL DEFAULT 0 CHECK (refund_inr >= 0),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS tickets (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    order_id INT NOT NULL REFERENCES orders(order_id) ON DELETE CASCADE,
    reason TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tickets_order_id ON tickets (order_id, created_at DESC);

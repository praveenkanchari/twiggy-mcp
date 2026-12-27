import json
import sqlite3
from pathlib import Path
from contextlib import contextmanager
from typing import Iterator, Optional
from .config import DATA_DIR, settings

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id TEXT PRIMARY KEY,
    full_name TEXT DEFAULT '',
    city TEXT DEFAULT 'Hyderabad',
    diet TEXT DEFAULT 'any',
    allergens_json TEXT DEFAULT '[]',
    budget REAL DEFAULT 1000,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS restaurants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    city TEXT NOT NULL,
    cuisine TEXT NOT NULL,
    rating REAL DEFAULT 0,
    delivery_time_mins INTEGER DEFAULT 30,
    is_pure_veg INTEGER DEFAULT 0,
    is_open INTEGER DEFAULT 1,
    description TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_restaurants_city ON restaurants(city);
CREATE INDEX IF NOT EXISTS idx_restaurants_cuisine ON restaurants(cuisine);

CREATE TABLE IF NOT EXISTS dishes (
    id TEXT PRIMARY KEY,
    restaurant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    description TEXT DEFAULT '',
    price REAL NOT NULL,
    is_veg INTEGER,
    is_jain INTEGER,
    is_eggetarian INTEGER,
    allergens_json TEXT,
    cuisine TEXT DEFAULT '',
    available INTEGER DEFAULT 1,
    FOREIGN KEY (restaurant_id) REFERENCES restaurants(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_dishes_restaurant ON dishes(restaurant_id);
CREATE INDEX IF NOT EXISTS idx_dishes_price ON dishes(price);

CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    title TEXT DEFAULT 'New Conversation',
    state TEXT NOT NULL DEFAULT 'IDLE',
    active_confirmation_id TEXT,
    last_restaurant_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations(user_id);

CREATE TABLE IF NOT EXISTS conversation_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata_json TEXT DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON conversation_messages(conversation_id);

CREATE TABLE IF NOT EXISTS carts (
    user_id TEXT PRIMARY KEY,
    restaurant_id TEXT,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cart_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    dish_id TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    UNIQUE(user_id, dish_id),
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY (dish_id) REFERENCES dishes(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS order_previews (
    confirmation_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    restaurant_id TEXT NOT NULL,
    cart_snapshot_hash TEXT NOT NULL,
    items_json TEXT NOT NULL,
    subtotal REAL NOT NULL,
    delivery_fee REAL NOT NULL,
    tax REAL NOT NULL,
    total REAL NOT NULL,
    requires_high_value_approval INTEGER NOT NULL DEFAULT 0,
    expires_at TEXT NOT NULL,
    used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_previews_user ON order_previews(user_id);

CREATE TABLE IF NOT EXISTS confirmation_approvals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    confirmation_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    cart_snapshot_hash TEXT NOT NULL,
    amount REAL NOT NULL,
    approved_at TEXT NOT NULL,
    UNIQUE(confirmation_id, user_id),
    FOREIGN KEY (confirmation_id) REFERENCES order_previews(confirmation_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    restaurant_id TEXT NOT NULL,
    confirmation_id TEXT UNIQUE NOT NULL,
    status TEXT NOT NULL,
    subtotal REAL NOT NULL,
    delivery_fee REAL NOT NULL,
    tax REAL NOT NULL,
    total REAL NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_orders_user ON orders(user_id);

CREATE TABLE IF NOT EXISTS order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    dish_id TEXT NOT NULL,
    dish_name TEXT NOT NULL,
    unit_price REAL NOT NULL,
    quantity INTEGER NOT NULL,
    line_total REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS order_status_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    status TEXT NOT NULL,
    note TEXT DEFAULT '',
    changed_at TEXT NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE
);
"""

class Database:
    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or settings.sqlite_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def seed_datasets(self, data_dir: Optional[Path] = None) -> dict:
        dd = data_dir or DATA_DIR
        rest_file = dd / "restaurants.json"
        dish_file = dd / "dishes.json"
        if not rest_file.exists() or not dish_file.exists():
            return {"restaurants": 0, "dishes": 0}
        restaurants = json.loads(rest_file.read_text(encoding="utf-8"))
        dishes = json.loads(dish_file.read_text(encoding="utf-8"))
        with self.transaction() as conn:
            for r in restaurants:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO restaurants
                    (id, name, city, cuisine, rating, delivery_time_mins, is_pure_veg, is_open, description)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r["id"],
                        r["name"],
                        r["city"],
                        r["cuisine"],
                        float(r.get("rating", 0)),
                        int(r.get("delivery_time_mins", 30)),
                        1 if r.get("is_pure_veg") else 0,
                        1 if r.get("is_open", True) else 0,
                        r.get("description", ""),
                    ),
                )
            for d in dishes:
                allergens_raw = d.get("allergens")
                allergens_json = json.dumps(allergens_raw) if isinstance(allergens_raw, list) else None
                is_veg = d.get("is_veg")
                is_jain = d.get("is_jain")
                is_egg = d.get("is_eggetarian")
                conn.execute(
                    """
                    INSERT OR IGNORE INTO dishes
                    (id, restaurant_id, name, description, price, is_veg, is_jain, is_eggetarian, allergens_json, cuisine, available)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        d["id"],
                        d["restaurant_id"],
                        d["name"],
                        d.get("description", ""),
                        float(d["price"]),
                        None if is_veg is None else (1 if is_veg else 0),
                        None if is_jain is None else (1 if is_jain else 0),
                        None if is_egg is None else (1 if is_egg else 0),
                        allergens_json,
                        d.get("cuisine", ""),
                        1 if d.get("available", True) else 0,
                    ),
                )
            rc = conn.execute("SELECT COUNT(*) FROM restaurants").fetchone()[0]
            dc = conn.execute("SELECT COUNT(*) FROM dishes").fetchone()[0]
        return {"restaurants": rc, "dishes": dc}

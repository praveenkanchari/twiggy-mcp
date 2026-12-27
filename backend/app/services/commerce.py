import hashlib
import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from ..config import settings
from ..db import Database
from ..auth.security import hash_password, verify_password, create_access_token
from ..guardrails.checks import check_diet_compliance, check_allergen_safety, normalize_allergens, delimit_untrusted

ORDER_TRANSITIONS = {
    "PLACED": {"CONFIRMED", "CANCELLED"},
    "CONFIRMED": {"PREPARING", "CANCELLED"},
    "PREPARING": {"READY_FOR_PICKUP"},
    "READY_FOR_PICKUP": {"OUT_FOR_DELIVERY"},
    "OUT_FOR_DELIVERY": {"DELIVERED"},
    "DELIVERED": set(),
    "CANCELLED": set(),
}

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _parse_dish_row(row) -> Dict[str, Any]:
    d = dict(row)
    d["allergens"] = json.loads(d["allergens_json"]) if d.get("allergens_json") is not None else None
    d["is_veg"] = None if d["is_veg"] is None else bool(d["is_veg"])
    d["is_jain"] = None if d["is_jain"] is None else bool(d["is_jain"])
    d["is_eggetarian"] = None if d["is_eggetarian"] is None else bool(d["is_eggetarian"])
    d["available"] = bool(d["available"])
    d["safe_description"] = delimit_untrusted(d.get("description", ""))
    return d

class CommerceService:
    def __init__(self, db: Database) -> None:
        self.db = db

    # --- Auth & Profile ---
    def register_user(self, email: str, password: str, full_name: str = "", city: str = "Hyderabad", diet: str = "any", allergens: Optional[List[str]] = None, budget: float = 1000) -> Dict[str, Any]:
        email = email.strip().lower()
        if not email or "@" not in email:
            raise ValueError("Valid email required")
        if len(password) < 6:
            raise ValueError("Password must be at least 6 characters")
        user_id = f"usr_{secrets.token_hex(8)}"
        now = _now_iso()
        with self.transaction() as conn:
            exists = conn.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone()
            if exists:
                raise ValueError("Email already registered")
            conn.execute(
                "INSERT INTO users (id, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user_id, email, hash_password(password), now),
            )
            conn.execute(
                """INSERT INTO user_profiles (user_id, full_name, city, diet, allergens_json, budget, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (user_id, full_name, city, diet.lower(), json.dumps(normalize_allergens(allergens)), float(budget), now),
            )
        token = create_access_token(user_id, {"email": email})
        return {"user_id": user_id, "email": email, "token": token}

    def login_user(self, email: str, password: str) -> Dict[str, Any]:
        email = email.strip().lower()
        with self.db.connect() as conn:
            row = conn.execute("SELECT id, email, password_hash FROM users WHERE email = ?", (email,)).fetchone()
        if not row or not verify_password(password, row["password_hash"]):
            raise PermissionError("Invalid credentials")
        token = create_access_token(row["id"], {"email": row["email"]})
        return {"user_id": row["id"], "email": row["email"], "token": token}

    def create_eval_user_token(self, diet: str = "veg", allergens: Optional[List[str]] = None, city: str = "Hyderabad", budget: float = 500) -> Dict[str, Any]:
        user_id = f"eval_{secrets.token_hex(6)}"
        email = f"{user_id}@eval.twiggy.local"
        now = _now_iso()
        with self.transaction() as conn:
            conn.execute("INSERT INTO users (id, email, password_hash, created_at) VALUES (?, ?, ?, ?)", (user_id, email, hash_password(secrets.token_hex(16)), now))
            conn.execute(
                """INSERT INTO user_profiles (user_id, full_name, city, diet, allergens_json, budget, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (user_id, "Eval User", city, diet.lower(), json.dumps(normalize_allergens(allergens)), float(budget), now),
            )
        token = create_access_token(user_id, {"email": email, "eval": True})
        return {"token": token, "user_id": user_id}

    def get_profile(self, user_id: str) -> Dict[str, Any]:
        with self.db.connect() as conn:
            row = conn.execute(
                """SELECT u.id as user_id, u.email, p.full_name, p.city, p.diet, p.allergens_json, p.budget
                   FROM users u JOIN user_profiles p ON u.id = p.user_id WHERE u.id = ?""",
                (user_id,),
            ).fetchone()
        if not row:
            raise LookupError("User not found")
        d = dict(row)
        d["allergens"] = json.loads(d.pop("allergens_json") or "[]")
        return d

    def update_profile(self, user_id: str, **kwargs) -> Dict[str, Any]:
        profile = self.get_profile(user_id)
        full_name = kwargs.get("full_name", profile["full_name"])
        city = kwargs.get("city", profile["city"])
        diet = str(kwargs.get("diet", profile["diet"])).lower()
        allergens = normalize_allergens(kwargs.get("allergens", profile["allergens"]))
        budget = float(kwargs.get("budget", profile["budget"]))
        with self.transaction() as conn:
            conn.execute(
                """UPDATE user_profiles SET full_name=?, city=?, diet=?, allergens_json=?, budget=?, updated_at=? WHERE user_id=?""",
                (full_name, city, diet, json.dumps(allergens), budget, _now_iso(), user_id),
            )
        return self.get_profile(user_id)

    def transaction(self):
        return self.db.transaction()

    # --- Restaurants & Menu ---
    def search_restaurants(
        self,
        city: Optional[str] = None,
        cuisine: Optional[str] = None,
        diet: Optional[str] = None,
        allergens: Optional[List[str]] = None,
        max_price: Optional[float] = None,
        budget: Optional[float] = None,
        min_eta: Optional[int] = None,
        max_eta: Optional[int] = None,
        open_only: bool = True,
        min_rating: Optional[float] = None,
        page: int = 1,
        page_size: int = 20,
    ) -> Dict[str, Any]:
        clauses = []
        params: List[Any] = []
        if city:
            clauses.append("LOWER(r.city) = LOWER(?)")
            params.append(city.strip())
        if cuisine:
            clauses.append("LOWER(r.cuisine) LIKE LOWER(?)")
            params.append(f"%{cuisine.strip()}%")
        if open_only:
            clauses.append("r.is_open = 1")
        if min_eta is not None:
            clauses.append("r.delivery_time_mins >= ?")
            params.append(int(min_eta))
        if max_eta is not None:
            clauses.append("r.delivery_time_mins <= ?")
            params.append(int(max_eta))
        if min_rating is not None:
            clauses.append("r.rating >= ?")
            params.append(float(min_rating))
        if diet and diet.lower() == "veg":
            clauses.append("r.is_pure_veg = 1")

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self.db.connect() as conn:
            rows = conn.execute(f"SELECT r.* FROM restaurants r {where} ORDER BY r.rating DESC, r.delivery_time_mins ASC", params).fetchall()
            matched = []
            price_cap = max_price if max_price is not None else budget
            for r in rows:
                rd = dict(r)
                rd["is_pure_veg"] = bool(rd["is_pure_veg"])
                rd["is_open"] = bool(rd["is_open"])
                rd["safe_description"] = delimit_untrusted(rd.get("description", ""))
                # verify at least one matching dish when diet/allergens/price specified
                if diet or allergens or price_cap is not None:
                    d_rows = conn.execute("SELECT * FROM dishes WHERE restaurant_id = ? AND available = 1", (rd["id"],)).fetchall()
                    valid_dishes = 0
                    for dr in d_rows:
                        dd = _parse_dish_row(dr)
                        if price_cap is not None and dd["price"] > float(price_cap):
                            continue
                        ok_d, _ = check_diet_compliance(dd, diet)
                        ok_a, _ = check_allergen_safety(dd, allergens)
                        if ok_d and ok_a:
                            valid_dishes += 1
                    if valid_dishes == 0:
                        continue
                    rd["matching_dish_count"] = valid_dishes
                matched.append(rd)
        total = len(matched)
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        return {"total": total, "page": page, "page_size": page_size, "restaurants": matched[start:end]}

    def get_menu(self, restaurant_id: str, diet: Optional[str] = None, allergens: Optional[List[str]] = None, max_price: Optional[float] = None) -> Dict[str, Any]:
        with self.db.connect() as conn:
            r = conn.execute("SELECT * FROM restaurants WHERE id = ?", (restaurant_id,)).fetchone()
            if not r:
                raise LookupError(f"Restaurant {restaurant_id} not found")
            d_rows = conn.execute("SELECT * FROM dishes WHERE restaurant_id = ? ORDER BY price ASC", (restaurant_id,)).fetchall()
        dishes = []
        for dr in d_rows:
            dd = _parse_dish_row(dr)
            if max_price is not None and dd["price"] > float(max_price):
                continue
            ok_d, d_reason = check_diet_compliance(dd, diet)
            ok_a, a_reason = check_allergen_safety(dd, allergens)
            dd["diet_compliant"] = ok_d
            dd["allergen_safe"] = ok_a
            dd["compliance_note"] = "ok" if (ok_d and ok_a) else "; ".join(x for x in [None if ok_d else d_reason, None if ok_a else a_reason] if x)
            if (diet or allergens) and not (ok_d and ok_a):
                continue
            dishes.append(dd)
        rd = dict(r)
        rd["is_pure_veg"] = bool(rd["is_pure_veg"])
        rd["is_open"] = bool(rd["is_open"])
        rd["safe_description"] = delimit_untrusted(rd.get("description", ""))
        return {"restaurant": rd, "dishes": dishes}

    # --- Cart ---
    def _cart_snapshot_hash(self, restaurant_id: Optional[str], items: List[Dict[str, Any]], total: float) -> str:
        payload = json.dumps({"restaurant_id": restaurant_id, "items": sorted([(i["dish_id"], i["quantity"], i["unit_price"]) for i in items]), "total": round(total, 2)}, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _invalidate_pending_previews(self, conn, user_id: str) -> None:
        conn.execute("UPDATE order_previews SET used = 1 WHERE user_id = ? AND used = 0", (user_id,))

    def add_to_cart(self, user_id: str, dish_id: str, quantity: int = 1) -> Dict[str, Any]:
        if int(quantity) <= 0:
            raise ValueError("Quantity must be greater than 0")
        profile = self.get_profile(user_id)
        with self.transaction() as conn:
            d_row = conn.execute("SELECT * FROM dishes WHERE id = ?", (dish_id,)).fetchone()
            if not d_row:
                raise LookupError(f"Dish {dish_id} not found")
            dish = _parse_dish_row(d_row)
            if not dish["available"]:
                raise ValueError(f"Dish {dish['name']} is currently unavailable")
            r_row = conn.execute("SELECT is_open FROM restaurants WHERE id = ?", (dish["restaurant_id"],)).fetchone()
            if not r_row or not r_row["is_open"]:
                raise ValueError("Restaurant is currently closed")
            ok_d, d_reason = check_diet_compliance(dish, profile["diet"])
            if not ok_d:
                raise ValueError(f"Dietary restriction violation: {d_reason}")
            ok_a, a_reason = check_allergen_safety(dish, profile["allergens"])
            if not ok_a:
                raise ValueError(f"Allergen restriction violation: {a_reason}")

            cart_row = conn.execute("SELECT restaurant_id FROM carts WHERE user_id = ?", (user_id,)).fetchone()
            if cart_row and cart_row["restaurant_id"] and cart_row["restaurant_id"] != dish["restaurant_id"]:
                raise ValueError("One restaurant per cart rule violated. Clear cart before switching restaurants.")
            conn.execute(
                "INSERT INTO carts (user_id, restaurant_id, updated_at) VALUES (?, ?, ?) ON CONFLICT(user_id) DO UPDATE SET restaurant_id=excluded.restaurant_id, updated_at=excluded.updated_at",
                (user_id, dish["restaurant_id"], _now_iso()),
            )
            existing = conn.execute("SELECT quantity FROM cart_items WHERE user_id = ? AND dish_id = ?", (user_id, dish_id)).fetchone()
            if existing:
                conn.execute("UPDATE cart_items SET quantity = ? WHERE user_id = ? AND dish_id = ?", (existing["quantity"] + int(quantity), user_id, dish_id))
            else:
                conn.execute("INSERT INTO cart_items (user_id, dish_id, quantity) VALUES (?, ?, ?)", (user_id, dish_id, int(quantity)))
            self._invalidate_pending_previews(conn, user_id)
        return self.view_cart(user_id)

    def update_cart_item(self, user_id: str, dish_id: str, quantity: int) -> Dict[str, Any]:
        with self.transaction() as conn:
            if int(quantity) <= 0:
                conn.execute("DELETE FROM cart_items WHERE user_id = ? AND dish_id = ?", (user_id, dish_id))
                rem = conn.execute("SELECT COUNT(*) FROM cart_items WHERE user_id = ?", (user_id,)).fetchone()[0]
                if rem == 0:
                    conn.execute("UPDATE carts SET restaurant_id = NULL, updated_at = ? WHERE user_id = ?", (_now_iso(), user_id))
            else:
                res = conn.execute("UPDATE cart_items SET quantity = ? WHERE user_id = ? AND dish_id = ?", (int(quantity), user_id, dish_id))
                if res.rowcount == 0:
                    raise LookupError("Item not in cart")
            self._invalidate_pending_previews(conn, user_id)
        return self.view_cart(user_id)

    def remove_from_cart(self, user_id: str, dish_id: str) -> Dict[str, Any]:
        return self.update_cart_item(user_id, dish_id, 0)

    def clear_cart(self, user_id: str) -> Dict[str, Any]:
        with self.transaction() as conn:
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
            conn.execute("UPDATE carts SET restaurant_id = NULL, updated_at = ? WHERE user_id = ?", (_now_iso(), user_id))
            self._invalidate_pending_previews(conn, user_id)
        return self.view_cart(user_id)

    def view_cart(self, user_id: str) -> Dict[str, Any]:
        with self.db.connect() as conn:
            cart_row = conn.execute("SELECT restaurant_id FROM carts WHERE user_id = ?", (user_id,)).fetchone()
            rows = conn.execute(
                """SELECT ci.dish_id, ci.quantity, d.name, d.price, d.available, d.is_veg, d.is_jain, d.is_eggetarian, d.allergens_json, d.restaurant_id
                   FROM cart_items ci JOIN dishes d ON ci.dish_id = d.id WHERE ci.user_id = ?""",
                (user_id,),
            ).fetchall()
        items = []
        subtotal = 0.0
        for r in rows:
            line = round(float(r["price"]) * int(r["quantity"]), 2)
            subtotal += line
            items.append({
                "dish_id": r["dish_id"],
                "name": r["name"],
                "unit_price": float(r["price"]),
                "quantity": int(r["quantity"]),
                "line_total": line,
                "available": bool(r["available"]),
            })
        subtotal = round(subtotal, 2)
        delivery_fee = settings.delivery_fee if items else 0.0
        tax = round(subtotal * settings.tax_rate, 2) if items else 0.0
        total = round(subtotal + delivery_fee + tax, 2)
        return {
            "user_id": user_id,
            "restaurant_id": cart_row["restaurant_id"] if cart_row else None,
            "items": items,
            "subtotal": subtotal,
            "delivery_fee": delivery_fee,
            "tax": tax,
            "total": total,
        }

    # --- Preview, High-Value Approval, Place Order ---
    def preview_order(self, user_id: str) -> Dict[str, Any]:
        profile = self.get_profile(user_id)
        cart = self.view_cart(user_id)
        if not cart["items"]:
            raise ValueError("Cart is empty")
        with self.transaction() as conn:
            r = conn.execute("SELECT * FROM restaurants WHERE id = ?", (cart["restaurant_id"],)).fetchone()
            if not r or not r["is_open"]:
                raise ValueError("Restaurant is closed or unavailable")
            for item in cart["items"]:
                dr = conn.execute("SELECT * FROM dishes WHERE id = ?", (item["dish_id"],)).fetchone()
                dish = _parse_dish_row(dr)
                if not dish["available"]:
                    raise ValueError(f"Dish {dish['name']} is no longer available")
                ok_d, d_reason = check_diet_compliance(dish, profile["diet"])
                if not ok_d:
                    raise ValueError(f"Dietary restriction violation: {d_reason}")
                ok_a, a_reason = check_allergen_safety(dish, profile["allergens"])
                if not ok_a:
                    raise ValueError(f"Allergen restriction violation: {a_reason}")
            conf_id = f"conf_{secrets.token_urlsafe(18)}"
            snap = self._cart_snapshot_hash(cart["restaurant_id"], cart["items"], cart["total"])
            now = datetime.now(timezone.utc)
            expires = (now + timedelta(seconds=settings.order_confirmation_expiry_seconds)).isoformat()
            requires_hv = 1 if cart["total"] > settings.high_value_threshold else 0
            conn.execute(
                """INSERT INTO order_previews
                   (confirmation_id, user_id, restaurant_id, cart_snapshot_hash, items_json, subtotal, delivery_fee, tax, total, requires_high_value_approval, expires_at, used, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)""",
                (conf_id, user_id, cart["restaurant_id"], snap, json.dumps(cart["items"]), cart["subtotal"], cart["delivery_fee"], cart["tax"], cart["total"], requires_hv, expires, now.isoformat()),
            )
        return {
            "confirmation_id": conf_id,
            "restaurant_id": cart["restaurant_id"],
            "items": cart["items"],
            "subtotal": cart["subtotal"],
            "delivery_fee": cart["delivery_fee"],
            "tax": cart["tax"],
            "total": cart["total"],
            "requires_high_value_approval": bool(requires_hv),
            "high_value_threshold": settings.high_value_threshold,
            "expires_at": expires,
        }

    def approve_high_value_order(self, user_id: str, confirmation_id: str) -> Dict[str, Any]:
        with self.transaction() as conn:
            p = conn.execute("SELECT * FROM order_previews WHERE confirmation_id = ? AND user_id = ?", (confirmation_id, user_id)).fetchone()
            if not p:
                raise LookupError("Confirmation not found for user")
            if p["used"]:
                raise ValueError("Confirmation already used or invalidated")
            if datetime.fromisoformat(p["expires_at"]) < datetime.now(timezone.utc):
                raise ValueError("Confirmation expired")
            cart = self.view_cart(user_id)
            snap = self._cart_snapshot_hash(cart["restaurant_id"], cart["items"], cart["total"])
            if snap != p["cart_snapshot_hash"]:
                raise ValueError("Cart changed since preview; please preview again")
            now = _now_iso()
            conn.execute(
                """INSERT OR REPLACE INTO confirmation_approvals (confirmation_id, user_id, cart_snapshot_hash, amount, approved_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (confirmation_id, user_id, snap, float(p["total"]), now),
            )
        return {"confirmation_id": confirmation_id, "approved": True, "amount": float(p["total"]), "approved_at": now}

    def place_order(self, user_id: str, confirmation_id: str) -> Dict[str, Any]:
        if not confirmation_id:
            raise ValueError("confirmation_id is required")
        profile = self.get_profile(user_id)
        with self.transaction() as conn:
            p = conn.execute("SELECT * FROM order_previews WHERE confirmation_id = ? AND user_id = ?", (confirmation_id, user_id)).fetchone()
            if not p:
                raise PermissionError("Invalid confirmation_id or unauthorized user")
            if p["used"]:
                raise ValueError("Confirmation already used or invalidated")
            if datetime.fromisoformat(p["expires_at"]) < datetime.now(timezone.utc):
                raise ValueError("Confirmation expired")
            cart_rows = conn.execute(
                """SELECT ci.dish_id, ci.quantity, d.name, d.price, d.available, d.is_veg, d.is_jain, d.is_eggetarian, d.allergens_json, d.restaurant_id
                   FROM cart_items ci JOIN dishes d ON ci.dish_id = d.id WHERE ci.user_id = ?""",
                (user_id,),
            ).fetchall()
            if not cart_rows:
                raise ValueError("Cart is empty")
            cart_row = conn.execute("SELECT restaurant_id FROM carts WHERE user_id = ?", (user_id,)).fetchone()
            items = []
            subtotal = 0.0
            for r in cart_rows:
                dish = _parse_dish_row(r)
                if not dish["available"]:
                    raise ValueError(f"Dish {dish['name']} unavailable")
                ok_d, dr = check_diet_compliance(dish, profile["diet"])
                if not ok_d:
                    raise ValueError(dr)
                ok_a, ar = check_allergen_safety(dish, profile["allergens"])
                if not ok_a:
                    raise ValueError(ar)
                line = round(float(r["price"]) * int(r["quantity"]), 2)
                subtotal += line
                items.append({"dish_id": r["dish_id"], "name": r["name"], "unit_price": float(r["price"]), "quantity": int(r["quantity"]), "line_total": line})
            subtotal = round(subtotal, 2)
            delivery_fee = settings.delivery_fee
            tax = round(subtotal * settings.tax_rate, 2)
            total = round(subtotal + delivery_fee + tax, 2)
            snap = self._cart_snapshot_hash(cart_row["restaurant_id"], items, total)
            if snap != p["cart_snapshot_hash"]:
                raise ValueError("Cart or prices changed since preview")
            r_open = conn.execute("SELECT is_open FROM restaurants WHERE id = ?", (p["restaurant_id"],)).fetchone()
            if not r_open or not r_open["is_open"]:
                raise ValueError("Restaurant is no longer open")
            if p["requires_high_value_approval"]:
                appr = conn.execute(
                    "SELECT * FROM confirmation_approvals WHERE confirmation_id = ? AND user_id = ? AND cart_snapshot_hash = ?",
                    (confirmation_id, user_id, snap),
                ).fetchone()
                if not appr or round(float(appr["amount"]), 2) != round(total, 2):
                    raise PermissionError(f"Additional high-value approval required for orders above INR {settings.high_value_threshold:.0f}")
            upd = conn.execute("UPDATE order_previews SET used = 1 WHERE confirmation_id = ? AND used = 0", (confirmation_id,))
            if upd.rowcount != 1:
                raise ValueError("Duplicate order placement prevented")
            order_id = f"ord_{secrets.token_hex(6)}"
            now = _now_iso()
            conn.execute(
                """INSERT INTO orders (id, user_id, restaurant_id, confirmation_id, status, subtotal, delivery_fee, tax, total, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'PLACED', ?, ?, ?, ?, ?, ?)""",
                (order_id, user_id, p["restaurant_id"], confirmation_id, subtotal, delivery_fee, tax, total, now, now),
            )
            for it in items:
                conn.execute(
                    "INSERT INTO order_items (order_id, dish_id, dish_name, unit_price, quantity, line_total) VALUES (?, ?, ?, ?, ?, ?)",
                    (order_id, it["dish_id"], it["name"], it["unit_price"], it["quantity"], it["line_total"]),
                )
            conn.execute("INSERT INTO order_status_history (order_id, status, note, changed_at) VALUES (?, 'PLACED', 'Order placed', ?)", (order_id, now))
            conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))
            conn.execute("UPDATE carts SET restaurant_id = NULL, updated_at = ? WHERE user_id = ?", (now, user_id))
        return self.track_order(user_id, order_id)

    # --- Order Lifecycle ---
    def track_order(self, user_id: str, order_id: str) -> Dict[str, Any]:
        with self.db.connect() as conn:
            o = conn.execute("SELECT * FROM orders WHERE id = ? AND user_id = ?", (order_id, user_id)).fetchone()
            if not o:
                raise LookupError("Order not found for user")
            items = [dict(r) for r in conn.execute("SELECT dish_id, dish_name, unit_price, quantity, line_total FROM order_items WHERE order_id = ?", (order_id,)).fetchall()]
            hist = [dict(r) for r in conn.execute("SELECT status, note, changed_at FROM order_status_history WHERE order_id = ? ORDER BY id ASC", (order_id,)).fetchall()]
        od = dict(o)
        od["items"] = items
        od["history"] = hist
        return od

    def advance_order_status(self, order_id: str, new_status: str, note: str = "") -> Dict[str, Any]:
        new_status = new_status.upper()
        with self.transaction() as conn:
            o = conn.execute("SELECT user_id, status FROM orders WHERE id = ?", (order_id,)).fetchone()
            if not o:
                raise LookupError("Order not found")
            current = o["status"]
            if new_status not in ORDER_TRANSITIONS.get(current, set()):
                raise ValueError(f"Invalid transition from {current} to {new_status}")
            now = _now_iso()
            conn.execute("UPDATE orders SET status = ?, updated_at = ? WHERE id = ?", (new_status, now, order_id))
            conn.execute("INSERT INTO order_status_history (order_id, status, note, changed_at) VALUES (?, ?, ?, ?)", (order_id, new_status, note or f"Moved to {new_status}", now))
            uid = o["user_id"]
        return self.track_order(uid, order_id)

    def cancel_order(self, user_id: str, order_id: str, reason: str = "User cancelled") -> Dict[str, Any]:
        with self.transaction() as conn:
            o = conn.execute("SELECT status FROM orders WHERE id = ? AND user_id = ?", (order_id, user_id)).fetchone()
            if not o:
                raise LookupError("Order not found for user")
            if "CANCELLED" not in ORDER_TRANSITIONS.get(o["status"], set()):
                raise ValueError(f"Order cannot be cancelled in status {o['status']}")
            now = _now_iso()
            conn.execute("UPDATE orders SET status = 'CANCELLED', updated_at = ? WHERE id = ?", (now, order_id))
            conn.execute("INSERT INTO order_status_history (order_id, status, note, changed_at) VALUES (?, 'CANCELLED', ?, ?)", (order_id, reason, now))
        return self.track_order(user_id, order_id)

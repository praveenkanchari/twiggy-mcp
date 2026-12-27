STATES = {
    "IDLE",
    "SEARCHING",
    "CART_MODIFIED",
    "PREVIEW_PENDING",
    "AWAITING_CONFIRMATION",
    "AWAITING_HIGH_VALUE_APPROVAL",
    "ORDER_PLACED",
}

def can_place_order(state: str, user_message: str) -> bool:
    low = (user_message or "").strip().lower()
    explicit_phrases = (
        "yes, place the order",
        "yes place the order",
        "confirm order",
        "place order",
        "place the order",
        "i confirm",
        "approve high value",
        "approve high-value",
    )
    if state not in ("AWAITING_CONFIRMATION", "AWAITING_HIGH_VALUE_APPROVAL"):
        return False
    # Reject ambiguous non-authorizations
    if low in ("looks good", "ok", "nice", "cool", "show me the total", "show total"):
        return False
    return any(p in low for p in explicit_phrases)

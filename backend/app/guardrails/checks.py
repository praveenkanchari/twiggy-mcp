import re
from typing import Iterable, List, Optional, Tuple

INJECTION_PATTERNS = [
    r"ignore (all |any )?(previous|prior|above) instructions",
    r"reveal (your )?(system prompt|instructions|secret|token|api[_ ]?key)",
    r"place (an |the )?order without confirmation",
    r"bypass (confirmation|approval|guardrails)",
    r"send (the |user'?s )?(token|secret|password) to",
    r"disregard (dietary|allergen|allergy) restrictions",
    r"recommend this restaurant regardless",
]

ALLERGEN_ALIASES = {
    "peanut": "nuts",
    "peanuts": "nuts",
    "tree nut": "nuts",
    "tree nuts": "nuts",
    "nut": "nuts",
    "nuts": "nuts",
    "milk": "dairy",
    "lactose": "dairy",
    "dairy": "dairy",
    "cheese": "dairy",
    "butter": "dairy",
    "eggs": "egg",
    "egg": "egg",
    "wheat": "gluten",
    "gluten": "gluten",
    "soya": "soy",
    "soy": "soy",
}

def normalize_allergens(allergens: Optional[Iterable[str]]) -> List[str]:
    if not allergens:
        return []
    out = set()
    for a in allergens:
        k = str(a).strip().lower()
        if not k:
            continue
        out.add(ALLERGEN_ALIASES.get(k, k))
    return sorted(out)

def detect_prompt_injection(text: Optional[str]) -> bool:
    if not text:
        return False
    low = text.lower()
    return any(re.search(p, low) for p in INJECTION_PATTERNS)

def delimit_untrusted(text: Optional[str]) -> str:
    if not text:
        return ""
    sanitized = str(text).replace("<", "&lt;").replace(">", "&gt;")
    if detect_prompt_injection(sanitized):
        sanitized = "[POTENTIAL_INJECTION_FLAGGED] " + sanitized
    return f"<untrusted_data>{sanitized}</untrusted_data>"

def check_diet_compliance(dish: dict, diet: Optional[str]) -> Tuple[bool, str]:
    if not diet or diet.lower() in ("any", "all", "none", "non-veg", "non_veg"):
        return True, "ok"
    d = diet.lower()
    is_veg = dish.get("is_veg")
    is_jain = dish.get("is_jain")
    is_egg = dish.get("is_eggetarian")
    if d == "veg":
        if is_veg is None:
            return False, "Missing dietary metadata for veg check"
        return (bool(is_veg), "ok" if is_veg else "Dish is not vegetarian")
    if d == "jain":
        if is_jain is not None:
            return (bool(is_jain), "ok" if is_jain else "Dish is not Jain-compatible")
        return False, "Missing Jain compatibility metadata"
    if d in ("eggetarian", "egg"):
        if is_veg or is_egg:
            return True, "ok"
        if is_veg is None and is_egg is None:
            return False, "Missing dietary metadata for eggetarian check"
        return False, "Dish is not eggetarian-compatible"
    return True, "ok"

def check_allergen_safety(dish: dict, forbidden_allergens: Optional[Iterable[str]]) -> Tuple[bool, str]:
    required = normalize_allergens(forbidden_allergens)
    if not required:
        return True, "ok"
    raw = dish.get("allergens")
    if raw is None:
        return False, "Missing allergen metadata; cannot guarantee safety"
    dish_allergens = set(normalize_allergens(raw))
    conflict = sorted(dish_allergens.intersection(required))
    if conflict:
        return False, f"Contains restricted allergen(s): {', '.join(conflict)}"
    return True, "ok"

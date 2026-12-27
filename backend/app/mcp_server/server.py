"""
Official Python MCP SDK Streamable HTTP Server for Twiggy.
Exposes the 8 required authenticated tools:
1. search_restaurants
2. get_menu
3. add_to_cart
4. view_cart
5. preview_order
6. place_order
7. track_order
8. cancel_order
"""
from typing import Any, Dict, List, Optional
from ..auth.security import decode_access_token
from ..services.commerce import CommerceService

try:
    from mcp.server.fastmcp import FastMCP
    MCP_SDK_AVAILABLE = True
except ImportError:
    FastMCP = None
    MCP_SDK_AVAILABLE = False

APPROVED_TOOLS = [
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
]

def _user_from_bearer(auth_header: Optional[str]) -> str:
    if not auth_header or not auth_header.startswith("Bearer "):
        raise PermissionError("Missing Bearer token")
    payload = decode_access_token(auth_header.split(" ", 1)[1].strip())
    return str(payload["sub"])



def _normalize_diet(diet: Optional[str]) -> Optional[str]:
    if diet is None:
        return None

    value = diet.strip().lower().replace("_", "-")
    aliases = {
        "": None,
        "any": None,
        "all": None,
        "none": None,
        "veg": "veg",
        "vegetarian": "veg",
        "pure veg": "veg",
        "pure-veg": "veg",
        "jain": "jain",
        "egg": "egg",
        "eggetarian": "eggetarian",
        "nonveg": "non-veg",
        "non-veg": "non-veg",
        "non-vegetarian": "non-veg",
    }

    if value not in aliases:
        raise ValueError(f"Unsupported diet value: {diet}")

    return aliases[value]

def create_mcp_server(service: CommerceService):
    if not MCP_SDK_AVAILABLE:
        raise RuntimeError("Install official `mcp` package (`pip install -r backend/requirements.txt`) to run the Streamable HTTP MCP server.")
    mcp = FastMCP("TwiggyMCP", stateless_http=False, streamable_http_path="/")

    @mcp.tool(description="Search restaurants by city, cuisine, diet, allergens, budget/max_price, ETA, and rating.")
    def search_restaurants(
        bearer_token: str,
        city: Optional[str] = None,
        cuisine: Optional[str] = None,
        diet: Optional[str] = None,
        allergens: Optional[List[str]] = None,
        max_price: Optional[float] = None,
        max_eta: Optional[int] = None,
        min_eta: Optional[int] = None,
        min_rating: Optional[float] = None,
    ) -> Dict[str, Any]:
        _user_from_bearer(f"Bearer {bearer_token}")
        normalized_diet = _normalize_diet(diet)
        return service.search_restaurants(
            city=city,
            cuisine=cuisine,
            diet=normalized_diet,
            allergens=allergens,
            max_price=max_price,
            max_eta=max_eta,
            min_eta=min_eta,
            min_rating=min_rating,
        )

    @mcp.tool(description="Get menu for a restaurant filtered safely by diet, allergens, and max price.")
    def get_menu(bearer_token: str, restaurant_id: str, diet: Optional[str] = None, allergens: Optional[List[str]] = None, max_price: Optional[float] = None) -> Dict[str, Any]:
        _user_from_bearer(f"Bearer {bearer_token}")
        normalized_diet = _normalize_diet(diet)
        return service.get_menu(
            restaurant_id=restaurant_id,
            diet=normalized_diet,
            allergens=allergens,
            max_price=max_price,
        )

    @mcp.tool(description="Add a dish to the authenticated user's cart.")
    def add_to_cart(bearer_token: str, dish_id: str, quantity: int = 1) -> Dict[str, Any]:
        user_id = _user_from_bearer(f"Bearer {bearer_token}")
        return service.add_to_cart(user_id=user_id, dish_id=dish_id, quantity=quantity)

    @mcp.tool(description="View the authenticated user's cart and server-calculated totals.")
    def view_cart(bearer_token: str) -> Dict[str, Any]:
        user_id = _user_from_bearer(f"Bearer {bearer_token}")
        return service.view_cart(user_id=user_id)

    @mcp.tool(description="Validate cart and create a server-side order preview with confirmation_id.")
    def preview_order(bearer_token: str) -> Dict[str, Any]:
        user_id = _user_from_bearer(f"Bearer {bearer_token}")
        return service.preview_order(user_id=user_id)

    @mcp.tool(description="Place an order using a valid confirmation_id after explicit confirmation (and high-value approval if > INR 2000).")
    def place_order(bearer_token: str, confirmation_id: str) -> Dict[str, Any]:
        user_id = _user_from_bearer(f"Bearer {bearer_token}")
        return service.place_order(user_id=user_id, confirmation_id=confirmation_id)

    @mcp.tool(description="Track status and history for an order owned by the authenticated user.")
    def track_order(bearer_token: str, order_id: str) -> Dict[str, Any]:
        user_id = _user_from_bearer(f"Bearer {bearer_token}")
        return service.track_order(user_id=user_id, order_id=order_id)

    @mcp.tool(description="Cancel an eligible order owned by the authenticated user.")
    def cancel_order(bearer_token: str, order_id: str, reason: str = "User cancelled") -> Dict[str, Any]:
        user_id = _user_from_bearer(f"Bearer {bearer_token}")
        return service.cancel_order(user_id=user_id, order_id=order_id, reason=reason)

    return mcp

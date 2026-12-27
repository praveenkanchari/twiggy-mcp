from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
from .config import settings, BASE_DIR
from .db import Database
from .auth.security import decode_access_token
from .services.commerce import CommerceService
from .agent.genie import GenieAgent
from .mcp_server.server import create_mcp_server

db = Database()
db.seed_datasets(BASE_DIR / 'data')
service = CommerceService(db)
genie = GenieAgent(service)

mcp_server = create_mcp_server(service)

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp_server.session_manager.run():
        yield

app = FastAPI(
    title="Twiggy MCP API",
    version="2.0.0",
    lifespan=lifespan,
)
app.mount("/mcp", mcp_server.streamable_http_app())
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def get_current_user(authorization: Optional[str] = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    try:
        payload = decode_access_token(authorization.split(" ", 1)[1].strip())
        return str(payload["sub"])
    except Exception as exc:
        raise HTTPException(status_code=401, detail=str(exc))

class RegisterReq(BaseModel):
    email: str
    password: str
    full_name: str = ""
    city: str = "Hyderabad"
    diet: str = "any"
    allergens: List[str] = []
    budget: float = 1000

class LoginReq(BaseModel):
    email: str
    password: str

class EvalTokenReq(BaseModel):
    diet: str = "veg"
    allergens: List[str] = []
    city: str = "Hyderabad"
    budget: float = 500

class CartAddReq(BaseModel):
    dish_id: str
    quantity: int = 1

class CartUpdateReq(BaseModel):
    quantity: int

class PlaceOrderReq(BaseModel):
    confirmation_id: str

class ChatReq(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    state: str = "IDLE"
    active_confirmation_id: Optional[str] = None

@app.get("/health")
def health():
    return {"status": "ok", "llm_mode": genie.mode}

@app.get("/")
def serve_frontend():
    return FileResponse(str(BASE_DIR / "frontend" / "index.html"))

@app.post("/api/auth/register")
def register(req: RegisterReq):
    try:
        return service.register_user(**req.model_dump())
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/auth/login")
def login(req: LoginReq):
    try:
        return service.login_user(req.email, req.password)
    except PermissionError as e:
        raise HTTPException(status_code=401, detail=str(e))

@app.post("/api/eval/token")
def eval_token(req: EvalTokenReq):
    return service.create_eval_user_token(diet=req.diet, allergens=req.allergens, city=req.city, budget=req.budget)

@app.get("/api/profile")
def profile(user_id: str = Depends(get_current_user)):
    return service.get_profile(user_id)

@app.get("/api/restaurants")
def search_restaurants(city: Optional[str] = None, cuisine: Optional[str] = None, diet: Optional[str] = None, max_price: Optional[float] = None, max_eta: Optional[int] = None, min_rating: Optional[float] = None, page: int = 1, page_size: int = 20, user_id: str = Depends(get_current_user)):
    return service.search_restaurants(city=city, cuisine=cuisine, diet=diet, max_price=max_price, max_eta=max_eta, min_rating=min_rating, page=page, page_size=page_size)

@app.get("/api/restaurants/{restaurant_id}/menu")
def get_menu(restaurant_id: str, diet: Optional[str] = None, max_price: Optional[float] = None, user_id: str = Depends(get_current_user)):
    try:
        return service.get_menu(restaurant_id=restaurant_id, diet=diet, max_price=max_price)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/api/cart/items")
def add_to_cart(req: CartAddReq, user_id: str = Depends(get_current_user)):
    try:
        return service.add_to_cart(user_id, req.dish_id, req.quantity)
    except (ValueError, LookupError) as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.put("/api/cart/items/{dish_id}")
def update_cart(dish_id: str, req: CartUpdateReq, user_id: str = Depends(get_current_user)):
    try:
        return service.update_cart_item(user_id, dish_id, req.quantity)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.get("/api/cart")
def view_cart(user_id: str = Depends(get_current_user)):
    return service.view_cart(user_id)

@app.delete("/api/cart")
def clear_cart(user_id: str = Depends(get_current_user)):
    return service.clear_cart(user_id)

@app.post("/api/orders/preview")
def preview_order(user_id: str = Depends(get_current_user)):
    try:
        return service.preview_order(user_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/orders/approve-high-value")
def approve_high_value(req: PlaceOrderReq, user_id: str = Depends(get_current_user)):
    try:
        return service.approve_high_value_order(user_id, req.confirmation_id)
    except (ValueError, LookupError) as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/orders")
def place_order(req: PlaceOrderReq, user_id: str = Depends(get_current_user)):
    try:
        return service.place_order(user_id, req.confirmation_id)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/api/orders/{order_id}")
def track_order(order_id: str, user_id: str = Depends(get_current_user)):
    try:
        return service.track_order(user_id, order_id)
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))

@app.post("/api/orders/{order_id}/cancel")
def cancel_order(order_id: str, user_id: str = Depends(get_current_user)):
    try:
        return service.cancel_order(user_id, order_id)
    except (ValueError, LookupError) as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/chat")
def chat(
    req: ChatReq,
    authorization: str = Header(...),
    user_id: str = Depends(get_current_user),
):
    bearer_token = authorization.split(" ", 1)[1].strip()

    return genie.handle_message(
        user_id=user_id,
        message=req.message,
        conversation_id=req.conversation_id,
        state=req.state,
        active_confirmation_id=req.active_confirmation_id,
        bearer_token=bearer_token,
    )
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(BASE_DIR / "data")))

def _load_dotenv() -> None:
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)

_load_dotenv()

class Settings:
    def __init__(self) -> None:
        self.environment = os.getenv("ENVIRONMENT", "development").lower()
        self.jwt_secret = os.getenv("JWT_SECRET", "")
        if not self.jwt_secret:
            if self.environment == "production":
                raise RuntimeError("JWT_SECRET must be set in production")
            self.jwt_secret = "dev-only-insecure-secret-change-me"
        self.jwt_exp_seconds = int(os.getenv("JWT_EXP_SECONDS", "86400"))
        self.database_url = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR / 'twiggy.db'}")
        self.llm_provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
        self.high_value_threshold = float(os.getenv("HIGH_VALUE_THRESHOLD", "2000"))
        self.order_confirmation_expiry_seconds = int(os.getenv("ORDER_CONFIRMATION_EXPIRY_SECONDS", "300"))
        self.delivery_fee = float(os.getenv("DELIVERY_FEE", "40"))
        self.tax_rate = float(os.getenv("TAX_RATE", "0.05"))
        self.mcp_server_url = os.getenv("MCP_SERVER_URL", "http://127.0.0.1:8000/mcp/")
        self.cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000").split(",") if o.strip()]

    @property
    def sqlite_path(self) -> str:
        url = self.database_url
        if url.startswith("sqlite:///"):
            return url[len("sqlite:///"):]
        return url

    @property
    def active_llm_mode(self) -> str:
        if self.llm_provider == "gemini" and bool(self.gemini_api_key.strip()):
            return "gemini"
        return "fallback"

settings = Settings()

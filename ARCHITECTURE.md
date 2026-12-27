# Twiggy MCP Architecture

```text
User -> Frontend (safe DOM textContent) -> FastAPI Chat/REST API
  -> Genie Agent (google-genai Gemini or deterministic fallback)
  -> TwiggyMCPClient (official MCP Streamable HTTP client)
  -> FastMCP Server (8 authenticated tools)
  -> CommerceService (guardrails + transactions + state machine)
  -> Persistent SQLite DB
```

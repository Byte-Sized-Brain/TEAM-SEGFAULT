import os
from dotenv import load_dotenv

load_dotenv()

SMTP_SERVER = os.getenv("SMTP_SERVER")
SMTP_PORT = int(os.getenv("SMTP_PORT") or 587)
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
USE_TLS = os.getenv("USE_TLS", "true").lower() in ("1","true","yes")
DEFAULT_RECIPIENT = os.getenv("DEFAULT_RECIPIENT")

# A helper to return a dict of SMTP settings
def smtp_config():
    return {
        "server": SMTP_SERVER,
        "port": SMTP_PORT,
        "sender": SENDER_EMAIL,
        "password": SENDER_PASSWORD,
        "use_tls": USE_TLS,
    }

import os
from dotenv import load_dotenv

load_dotenv()


TELEGRAM_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN")


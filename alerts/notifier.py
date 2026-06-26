from twilio.rest import Client
import os
from dotenv import load_dotenv

load_dotenv()

class Notifier:
    def __init__(self):
        sid = os.getenv("TWILIO_SID")
        token = os.getenv("TWILIO_AUTH")

        if not sid or not token:
            raise ValueError("Twilio SID or Auth Token missing")

        self.client = Client(sid, token)

        self.from_number = os.getenv("TWILIO_FROM")
        self.to_number = os.getenv("TWILIO_TO")

        if not self.from_number or not self.to_number:
            raise ValueError("Phone numbers not set in .env")

    def send(self, message):
        self.client.messages.create(
            body=message,
            from_=self.from_number,
            to=self.to_number # type: ignore
        )
import os
import sys
import requests
from twilio.rest import Client

class CallManager:
    def __init__(self):
        self.twilio_client = Client(
            os.getenv('TWILIO_ACCOUNT_SID'),
            os.getenv('TWILIO_AUTH_TOKEN')
        )
        self.twilio_phone = os.getenv('TWILIO_PHONE_NUMBER')
        self.server_url = "http://localhost:5000"
    
    def check_server(self) -> bool:
        """Check if server is running"""
        try:
            response = requests.get(f"{self.server_url}/health", timeout=2)
            return response.status_code == 200
        except:
            return False
    
    def make_call(self, to_number: str) -> dict:
        """Make outbound call"""
        if not to_number.startswith('+'):
            if to_number.startswith('1') and len(to_number) == 11:
                to_number = '+' + to_number
            elif len(to_number) == 10:
                to_number = '+1' + to_number
            else:
                return {'error': 'Invalid phone number format'}
        
        public_url = os.getenv('PUBLIC_URL')
        if not public_url:
            return {
                'error': 'PUBLIC_URL not set',
                'solution': 'Set PUBLIC_URL in .env with your public URL (ngrok, etc.)'
            }
        
        webhook_url = f"{public_url.rstrip('/')}/voice/incoming"
        status_url = f"{public_url.rstrip('/')}/voice/status"
        
        try:
            call = self.twilio_client.calls.create(
                to=to_number,
                from_=self.twilio_phone,
                url=webhook_url,
                status_callback=status_url
            )
            
            return {
                'success': True,
                'call_sid': call.sid,
                'status': call.status,
                'to': to_number
            }
        except Exception as e:
            return {'error': str(e)}
    
    def interactive_mode(self):
        """Interactive call mode"""
        print("\n📞 Interactive Call Mode")
        print("Type 'quit' to exit\n")
        
        while True:
            phone = input("Enter phone number: ").strip()
            
            if phone.lower() in ['quit', 'exit', 'q']:
                break
            
            if not phone:
                continue
            
            result = self.make_call(phone)
            
            if 'success' in result:
                print(f"✅ Call initiated to {result['to']}")
                print(f"   Call SID: {result['call_sid']}")
                print(f"   Status: {result['status']}\n")
            else:
                print(f"❌ Failed: {result.get('error', 'Unknown error')}\n")
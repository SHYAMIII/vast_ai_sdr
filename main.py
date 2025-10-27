#!/usr/bin/env python3
"""
Twilio RAG Voice System with Custom System Prompts
Complete system for RAG + Twilio voice calls with customizable AI behavior

Usage:
  python main.py build              # Build RAG database
  python main.py test               # Test RAG locally
  python main.py server             # Start Twilio server
  python main.py call               # Make outbound calls (interactive)
  python main.py call +1234567890   # Make single outbound call
  python main.py prompt             # View current system prompt
  python main.py prompt "New prompt" # Update system prompt
"""

import sys
import os
import time
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from rag_system import RAGSystem
from server import TwilioRAGServer
from call_manager import CallManager

def build_rag():
    """Build RAG database"""
    print("\n" + "="*60)
    print("📦 Building RAG Database")
    print("="*60)
    
    data_file = os.getenv('DATA_FILE')
    if not data_file:
        print("❌ DATA_FILE not set in .env")
        sys.exit(1)
    
    rag_system = RAGSystem()
    
    try:
        chunk_count = rag_system.build_database(data_file)
        print(f"\n✅ RAG Database Built Successfully!")
        print(f"   Chunks: {chunk_count}")
        print(f"   System Prompt: {rag_system.system_prompt[:100]}...")
    except Exception as e:
        print(f"❌ Failed to build RAG database: {e}")
        sys.exit(1)

def test_rag():
    """Test RAG system locally"""
    print("\n" + "="*60)
    print("🧪 Testing RAG System")
    print("="*60)
    
    rag_system = RAGSystem()
    
    try:
        stats = rag_system.get_stats()
        config = rag_system.get_config()
        print(f"✅ RAG system loaded: {stats['chunks']} chunks")
        print(f"🔧 System Prompt: {config['system_prompt']}")
        
        # Test Ollama
        import ollama
        ollama.list()
        print("✅ Ollama is running")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure RAG database is built and Ollama is running")
        sys.exit(1)
    
    print("\n💬 Ready for questions! Type 'quit' to exit\n")
    
    while True:
        question = input("❓ Question: ").strip()
        if question.lower() in ['quit', 'exit', 'q']:
            break
        
        if not question:
            continue
        
        start = time.time()
        
        try:
            answer = rag_system.query(question)
            latency = time.time() - start
            
            print(f"⏱️  Latency: {latency:.2f}s")
            print(f"💡 Answer: {answer}\n")
            
        except Exception as e:
            print(f"❌ Error: {e}\n")

def start_server():
    """Start the Twilio RAG server"""
    try:
        server = TwilioRAGServer()
        port = int(os.getenv('PORT', 5000))
        server.start(port=port)
    except Exception as e:
        print(f"❌ Failed to start server: {e}")
        sys.exit(1)

def make_calls():
    """Handle outbound calls"""
    call_manager = CallManager()
    
    if not call_manager.check_server():
        print("❌ Server not running on localhost:5000")
        print("💡 Start server first: python main.py server")
        sys.exit(1)
    
    print("✅ Server is running")
    
    if len(sys.argv) > 2:
        # Single call mode
        phone = sys.argv[2]
        result = call_manager.make_call(phone)
        
        if 'success' in result:
            print(f"✅ Call initiated to {result['to']}")
            print(f"   Call SID: {result['call_sid']}")
            print(f"   Status: {result['status']}")
        else:
            print(f"❌ Failed: {result.get('error', 'Unknown error')}")
    else:
        # Interactive mode
        call_manager.interactive_mode()

def manage_prompt():
    """View or update system prompt"""
    if len(sys.argv) > 2:
        # Update prompt
        new_prompt = sys.argv[2]
        
        # Check if server is running
        try:
            response = requests.get("http://localhost:5000/health", timeout=2)
            if response.status_code == 200:
                # Update via API
                update_response = requests.post(
                    "http://localhost:5000/update-prompt",
                    json={"prompt": new_prompt},
                    timeout=5
                )
                
                if update_response.status_code == 200:
                    result = update_response.json()
                    print(f"✅ System prompt updated!")
                    print(f"🔧 New prompt: {result['new_prompt_preview']}")
                else:
                    error = update_response.json()
                    print(f"❌ Failed to update prompt: {error.get('error', 'Unknown error')}")
            else:
                print("❌ Server not running. Prompt will be used when server starts.")
                # Update .env file for future server starts
                update_env_prompt(new_prompt)
                
        except requests.exceptions.ConnectionError:
            print("❌ Server not running. Updating .env for future use...")
            update_env_prompt(new_prompt)
            
    else:
        # View current prompt
        rag_system = RAGSystem()
        config = rag_system.get_config()
        print(f"\n🔧 Current System Prompt:")
        print(f"   {config['system_prompt']}")
        print(f"\n📏 Max Response Length: {config['max_response_length']}")
        print(f"🌡️  Temperature: {config['temperature']}")

def update_env_prompt(new_prompt: str):
    """Update prompt in .env file"""
    env_file = '.env'
    
    # Read current .env
    if os.path.exists(env_file):
        with open(env_file, 'r') as f:
            lines = f.readlines()
    else:
        lines = []
    
    # Update or add SYSTEM_PROMPT line
    prompt_line = f'SYSTEM_PROMPT={new_prompt}\n'
    found = False
    
    for i, line in enumerate(lines):
        if line.startswith('SYSTEM_PROMPT='):
            lines[i] = prompt_line
            found = True
            break
    
    if not found:
        lines.append(prompt_line)
    
    # Write back
    with open(env_file, 'w') as f:
        f.writelines(lines)
    
    print(f"✅ Updated .env with new system prompt")
    print(f"🔧 Restart server for changes to take effect")

def print_usage():
    """Print usage information"""
    print("""
Twilio RAG Voice System with Custom System Prompts

Usage:
  python main.py build              Build RAG database
  python main.py test               Test RAG locally
  python main.py server             Start Twilio server
  python main.py call               Make calls (interactive)
  python main.py call +1234567890   Make single call
  python main.py prompt             View current system prompt
  python main.py prompt "New text"  Update system prompt

Examples:
  python main.py prompt "You are a friendly customer service agent. Keep responses under 2 sentences and sound natural."
  python main.py prompt "Act as a technical support expert. Be precise and solution-oriented."

Setup:
  1. Configure SYSTEM_PROMPT in .env to control AI behavior
  2. Set MAX_RESPONSE_LENGTH to control answer length
  3. Set RESPONSE_TEMPERATURE for creativity (0.1-1.0)
""")

def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print_usage()
        sys.exit(0)
    
    command = sys.argv[1].lower()
    
    if command == 'build':
        build_rag()
    elif command == 'test':
        test_rag()
    elif command == 'server':
        start_server()
    elif command == 'call':
        make_calls()
    elif command == 'prompt':
        manage_prompt()
    elif command in ['help', '-h', '--help']:
        print_usage()
    else:
        print(f"❌ Unknown command: {command}")
        print_usage()
        sys.exit(1)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Interrupted. Goodbye!")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)
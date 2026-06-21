import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import the Flask application from the ui package
from src.ui import app
from src.memory import init_db

if __name__ == "__main__":
    # Initialize the database schemas
    init_db()
    
    port = int(os.environ.get("PORT", 5000))
    print(f"\n========================================================")
    print(f"Starting Barnaby: Empathetic Memory Engine...")
    print(f"Server is listening on http://127.0.0.1:{port}")
    print(f"Memory Dashboard is available at http://127.0.0.1:{port}/dashboard")
    print(f"========================================================\n")
    
    app.run(host="0.0.0.0", port=port, debug=True)

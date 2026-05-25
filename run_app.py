import sys
import subprocess
import webbrowser
import time
from pathlib import Path

sys.path.insert(0, ".")

if __name__ == "__main__":
    print("=" * 55)
    print("  DEEPSHIELD AI — 3D WEB INTERFACE")
    print("=" * 55)
    print("Starting FastAPI server...")
    print("Opening browser at http://localhost:8000")
    print("Press Ctrl+C to stop")
    print("=" * 55)

    def open_browser():
        time.sleep(2)
        webbrowser.open("http://localhost:8000")

    import threading
    threading.Thread(target=open_browser, daemon=True).start()

    import uvicorn
    uvicorn.run(
        "app.api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
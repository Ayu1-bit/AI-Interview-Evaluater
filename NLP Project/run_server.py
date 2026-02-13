"""Simple launcher that captures all errors."""
import sys
import os

# Force UTF-8 output on Windows
if sys.platform == "win32":
    os.environ["PYTHONIOENCODING"] = "utf-8"
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass

# Change to the script directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

print("[LAUNCHER] Starting PrepAI server...")
print(f"[LAUNCHER] Python: {sys.executable}")
print(f"[LAUNCHER] CWD: {os.getcwd()}")
sys.stdout.flush()

try:
    print("[LAUNCHER] Importing Flask app...")
    sys.stdout.flush()
    
    # Import the app object directly (skip the __main__ block)
    from app import app
    
    print("[LAUNCHER] Flask app imported OK")
    sys.stdout.flush()
    
    print("[LAUNCHER] Starting waitress on http://127.0.0.1:5000 ...")
    sys.stdout.flush()
    
    from waitress import serve
    serve(app, host="127.0.0.1", port=5000)

except Exception as e:
    print(f"[LAUNCHER] FATAL ERROR: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    input("[LAUNCHER] Press Enter to exit...")

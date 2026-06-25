"""Check Python, packages, and Ollama models are available."""
import importlib
import sys

REQUIRED_MODELS = ["llama3.2:latest", "nomic-embed-text:latest"]
PACKAGES = ["deepeval", "ollama", "numpy", "dotenv", "pytest"]

ok = True


def fail(msg):
    global ok
    ok = False
    print(f"FAIL  {msg}")


def check_python():
    if sys.version_info[:2] == (3, 12):
        print(f"ok    Python {sys.version.split()[0]}")
    else:
        fail(f"Python {sys.version.split()[0]} (expected 3.12)")


def check_packages():
    for pkg in PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"ok    import {pkg}")
        except Exception as e:
            fail(f"import {pkg}: {e}")


def check_ollama():
    try:
        import ollama
        installed = {m.model for m in ollama.list().models}
    except Exception as e:
        fail(f"cannot reach Ollama ({e}); is 'ollama serve' running?")
        return

    print(f"ok    Ollama reachable ({len(installed)} models)")
    for model in REQUIRED_MODELS:
        if model in installed:
            print(f"ok    model {model}")
        else:
            fail(f"missing model {model}  ->  ollama pull {model}")


if __name__ == "__main__":
    check_python()
    check_packages()
    check_ollama()
    print("ready" if ok else "fix the items above")
    sys.exit(0 if ok else 1)

import os

base_dir = os.path.dirname(os.path.abspath(__file__))
cloner_root = os.path.join(base_dir, "..", "cloner")

folders = ["controller", "routes", "services", "utils", "views"]

files = [
    "controller/__init__.py",
    "routes/__init__.py",
    "services/__init__.py",
    "utils/__init__.py",
    "views/__init__.py",
    "views/logger.py",
    "cloner_server.py",
    "requirements.txt",
    ".env",
]


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"✅ Created directory: {path}")


def ensure_file(path):
    if not os.path.exists(path):
        with open(path, "w") as f:
            if path.endswith(".py"):
                f.write("# " + os.path.basename(path))
        print(f"✅ Created file: {path}")


if __name__ == "__main__":
    for folder in folders:
        ensure_dir(os.path.join(cloner_root, folder))

    for file in files:
        ensure_file(os.path.join(cloner_root, file))

    print("\n🚀 Cloner project initialized successfully.")

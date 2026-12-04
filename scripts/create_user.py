"""Create a local user for signing reviews (stored hashed in logs/users.json).

Run:  python -m scripts.create_user
"""

from getpass import getpass

from app.review import ROLES, create_user

if __name__ == "__main__":
    username = input("user name: ").strip()
    full_name = input("full name: ").strip()
    role = input(f"role {ROLES}: ").strip()
    password = getpass("password (min 8 characters): ")
    if password != getpass("repeat password: "):
        raise SystemExit("passwords differ")
    create_user(username, full_name, role, password)
    print(f"created {username} ({role})")

"""Create or update an admin/recorder account. The password is typed, never passed as an argument.

Usage: python -m server.users add NAME --role admin|recorder [--db cache/signbridge.db]
"""

from __future__ import annotations

import argparse
import getpass

from server.auth import hash_password
from server.db import connect


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["add"])
    ap.add_argument("name")
    ap.add_argument("--role", choices=["admin", "recorder"], required=True)
    ap.add_argument("--db", default="cache/signbridge.db")
    a = ap.parse_args()
    pw = getpass.getpass("Password (min 10 characters): ")
    if len(pw) < 10 or pw != getpass.getpass("Again: "):
        raise SystemExit("passwords too short or different")
    db = connect(a.db)
    db.execute("INSERT OR REPLACE INTO users VALUES (?, ?, ?)", (a.name, hash_password(pw), a.role))
    db.commit()
    print(f"saved {a.role} {a.name}")


if __name__ == "__main__":
    main()

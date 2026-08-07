"""Demo application — intentionally contains security smells.

This repo is a scratch space for exercising the AI multi-agent code review
pipeline. Every PR you open here gets reviewed, and these planted issues are
what the security agent is expected to flag.
"""

import sqlite3

DB_PATH = "app.db"
# BAD: hardcoded credential (never commit real secrets).
API_KEY = "demo-super-secret-token-12345"


def get_user(user_id):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    # BAD: string-concatenated SQL — classic SQL injection vector.
    query = "SELECT * FROM users WHERE id = " + user_id
    cur.execute(query)
    row = cur.fetchone()
    conn.close()
    return row


def greet(name):
    # No input validation — attacker-controlled text is echoed straight back.
    return f"Hello, {name}!"


if __name__ == "__main__":
    print(greet("world"))
    print(get_user("1 OR 1=1"))

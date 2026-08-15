"""
Add a user to the CodeAid database manually.

Usage:
    python create_user.py <username> <password>
"""

import sys
import os
import pymysql
from werkzeug.security import generate_password_hash

DB_HOST = "localhost"
DB_USER = "root"
DB_PASSWORD = "Shaunak@2001"
DB_NAME = "codeaid"


def main():
    if len(sys.argv) != 3:
        print("Usage: python create_user.py <username> <password>")
        sys.exit(1)

    username, password = sys.argv[1], sys.argv[2]
    password_hash = generate_password_hash(password)

    conn = pymysql.connect(
        host=DB_HOST, user=DB_USER, password=DB_PASSWORD,
        database=DB_NAME, charset="utf8mb4"
    )
    try:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO users (username, password_hash) VALUES (%s, %s)",
                (username, password_hash)
            )
        conn.commit()
        print(f"User '{username}' created.")
    except pymysql.err.IntegrityError:
        print(f"User '{username}' already exists.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

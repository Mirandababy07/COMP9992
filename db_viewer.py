#!/usr/bin/env python3
from __future__ import annotations

import sqlite3

from flask import Flask, jsonify, render_template, request

from query_sqlite import DB_PATH, get_meta, run_query

app = Flask(__name__)
PORT = 8765


def open_db() -> sqlite3.Connection:
    if not DB_PATH.is_file():
        raise FileNotFoundError(f"{DB_PATH} not found — run build_sqlite.py first")
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


@app.route("/")
def index():
    return render_template("db_viewer.html")


@app.route("/api/meta")
def api_meta():
    conn = open_db()
    try:
        return jsonify(get_meta(conn))
    finally:
        conn.close()


@app.route("/api/query")
def api_query():
    mode = request.args.get("mode", "report")
    params = {k: v for k, v in request.args.items() if k != "mode"}

    conn = open_db()
    try:
        return jsonify(run_query(conn, mode, params))
    except ValueError as err:
        return jsonify({"error": str(err), "mode": mode}), 400
    finally:
        conn.close()


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}  db={DB_PATH}")
    app.run(host="127.0.0.1", port=PORT)

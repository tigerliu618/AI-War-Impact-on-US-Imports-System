"""Atomic visit counts; optional durable shared PostgreSQL backend."""
import os
import sqlite3
from pathlib import Path
import streamlit as st

def record_visit():
    url=os.getenv('VISITOR_DATABASE_URL')
    if not url:
        try: url=st.secrets.get('VISITOR_DATABASE_URL')
        except Exception: pass
    try:
        if url:
            import psycopg
            with psycopg.connect(url,connect_timeout=8) as conn:
                with conn.cursor() as cur:
                    cur.execute('CREATE TABLE IF NOT EXISTS war_import_visits (id INTEGER PRIMARY KEY, total BIGINT NOT NULL)')
                    cur.execute('INSERT INTO war_import_visits VALUES (1,1) ON CONFLICT (id) DO UPDATE SET total=war_import_visits.total+1 RETURNING total')
                    total=cur.fetchone()[0]
            return total,'Persistent shared counter'
        path=Path(os.getenv('VISITOR_SQLITE_PATH','data/visits.sqlite3'))
        path.parent.mkdir(parents=True,exist_ok=True)
        with sqlite3.connect(path,timeout=15) as conn:
            conn.execute('CREATE TABLE IF NOT EXISTS visits (id INTEGER PRIMARY KEY, total INTEGER NOT NULL)')
            conn.execute('INSERT INTO visits VALUES (1,1) ON CONFLICT(id) DO UPDATE SET total=total+1')
            total=conn.execute('SELECT total FROM visits WHERE id=1').fetchone()[0]
        return total,'Local counter; may reset on cloud redeploy'
    except Exception:
        return None,'Counter database unavailable'

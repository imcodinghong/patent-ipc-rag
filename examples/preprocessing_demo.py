"""Aggregate synthetic application records by IPC main group and filing year.

Run with Python 3.10+ from the repository root. No patent files are required.
"""
import re
import sqlite3
from contextlib import closing
from pathlib import Path


def main_group(value):
    """Extract a main group, not a full validation of an IPC symbol."""
    if not value:
        return None
    symbol = re.sub(r"[^A-Z0-9/]", "", str(value).upper())
    match = re.match(r"^([A-HY][0-9]{2}[A-Z])0*([0-9]{1,4})/", symbol)
    if not match:
        return None
    return f"{match[1]} {int(match[2])}/00"


def filing_year(value):
    found = re.search(r"(?:19|20)[0-9]{2}", str(value))
    return int(found[0]) if found else None


def load_inputs(conn, applications, classifications):
    conn.create_function("ipc_main_group", 1, main_group, deterministic=True)
    conn.create_function("app_year", 1, filing_year, deterministic=True)
    conn.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
    conn.executemany("INSERT INTO bibliography VALUES (?, ?)", applications)
    conn.executemany("INSERT INTO ipc VALUES (?, ?)", classifications)


def aggregate(conn, start=2015, end=2023):
    """Keep different main groups for a filing, collapsing repeats within each."""
    if start > end:
        raise ValueError("Invalid year interval")
    conn.execute("DROP TABLE IF EXISTS temp.filings")
    conn.execute("""
        CREATE TEMP TABLE filings AS
        SELECT DISTINCT b.application_number AS number,
               app_year(b.application_date) AS year,
               ipc_main_group(i.ipc_number) AS tech
        FROM bibliography AS b JOIN ipc AS i USING (application_number)
        WHERE app_year(b.application_date) BETWEEN ? AND ?
          AND ipc_main_group(i.ipc_number) IS NOT NULL
    """, (start, end))
    # The first index supports document lookups, the second supports grouping.
    conn.execute("CREATE INDEX temp.by_number ON filings(number)")
    conn.execute("CREATE INDEX temp.by_tech_year ON filings(tech, year)")
    return conn.execute("""
        SELECT tech, year, COUNT(DISTINCT number)
        FROM filings GROUP BY tech, year ORDER BY tech, year
    """).fetchall()


def main():
    applications = [("A", "2021-01-01"), ("B", "2021-05-03"),
                    ("C", "2014-01-01"), ("D", "2021-05-03")]
    codes = [("A", "H01L 21/02"), ("A", "h01l0021/04"), ("A", "G06F 3/01"),
             ("B", "H01L 21/02"), ("C", "H01L 21/02"), ("D", "???")]
    with closing(sqlite3.connect(":memory:")) as conn:
        load_inputs(conn, applications, codes)
        for tech, year, count in aggregate(conn):
            print(f"{tech} | {year} | {count}")


if __name__ == "__main__":
    main()

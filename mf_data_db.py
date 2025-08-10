import logging
import os
from datetime import date, timedelta
from typing import Optional, Tuple

import duckdb
import pandas as pd
from duckdb import DuckDBPyConnection

from nav_downloader import load_nav_historical

log_level = logging.INFO
if os.environ.get("DEBUG") == "1":
    log_level = logging.DEBUG

logging.basicConfig(level=log_level, format="%(asctime)s - %(levelname)s - %(message)s")

MF_DATA_DB = "./mf_data.db"
REFERENCE_START_DATE = date(year=2008, month=1, day=1)
REFERENCE_END_DATE = date(year=2008, month=1, day=5)


def previous_weekday(input_date: date) -> date:
    """Always get the previous weekday"""
    weekday = input_date.weekday()

    if weekday < 5:  # Already a weekday
        return input_date
    elif weekday == 5:  # Saturday
        return input_date - timedelta(days=1)  # Friday
    else:  # Sunday
        return input_date - timedelta(days=2)  # Friday


def table_exists(conn: DuckDBPyConnection, table_name: str) -> bool:
    """Checks if a table exists in the DuckDB connection."""
    query = f"""
    SELECT
        COUNT(*)
    FROM
        information_schema.tables
    WHERE
        table_name = '{table_name}';
    """
    result = conn.execute(query).fetchone()[0]
    return result > 0


class Reader:
    def __init__(self):
        self._conn: DuckDBPyConnection = duckdb.connect(MF_DATA_DB, read_only=True)

    def fetch_mfs_in_period(
        self,
        *,
        scheme_type: str,
        period_in_years: int,
        addnl_filters: str = "",
    ) -> pd.DataFrame:
        end_date = previous_weekday(date.today())
        start_date = previous_weekday(
            date(
                year=end_date.year - period_in_years,
                month=end_date.month,
                day=end_date.day,
            )
        )
        logging.info(f"Fetching data for date range: {start_date=}, {end_date=}")
        df = self._conn.execute(
            f"""
            with nav_data_last_n_years as (
                select *
                from nav_data
                where
                    cast(Date as date) between $1 and $2
                    and "Scheme Type" = $3
                    {addnl_filters}
            )
            select
                "Scheme Code", "Scheme Name", "Fund House", "Scheme Type",
                first("Net Asset Value" order by Date) "Start NAV",
                last("Net Asset Value" order by Date) "End NAV",
                cast(min(Date) as date) "Start Date",
                cast(max(Date) as date) "End Date",
                list({{"Date": Date, "NAV": "Net Asset Value"}} order by Date) as "NAVs With Dates",
            from nav_data_last_n_years
            group by all
            having
                cast(min(Date) as date) = $1
                and cast(max(Date) as date) = $2
            """,
            [start_date, end_date, scheme_type],
        ).df()
        df["Start Date"] = df["Start Date"].dt.date
        df["End Date"] = df["End Date"].dt.date
        df["CAGR"] = (df["End NAV"] / df["Start NAV"]) ** (1 / period_in_years) - 1
        return df


class Writer(Reader):
    def __init__(self):
        self._conn: DuckDBPyConnection = duckdb.connect(MF_DATA_DB, read_only=False)
        if not table_exists(self._conn, "nav_data"):
            df_sample = load_nav_historical(REFERENCE_START_DATE, REFERENCE_END_DATE)
            self._conn.register("nav_data_sample", df_sample)
            self._conn.execute(
                "create or replace table nav_data as select * from nav_data_sample"
            )
            self._conn.execute(
                'alter table nav_data add primary key ("Scheme Type", "Scheme Name", "Date")'
            )
            self._conn.unregister("nav_data_sample")
        self._conn.execute("SET memory_limit='8GB'")
        self._conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_nav_data_covering
        ON nav_data ("Scheme Type", Date, "Scheme Code", "Net Asset Value", "Scheme Name", "Fund House");
        """)

    def update_nav_data(self, date_range: Optional[Tuple[date, date]] = None):
        if date_range is None:
            [max_available_date] = self._conn.sql(
                "select max(Date) as max_date from nav_data"
            ).fetchone()
            today = date.today()
            if today <= max_available_date:
                logging.info("Data already updated")
            start, end = max_available_date + timedelta(days=1), today
        else:
            start, end = date_range
        logging.info(f"New data will be downloaded from {start} - {end}")
        df_new = load_nav_historical(start, end)
        if df_new.shape[0]:
            self._conn.register("df_new", df_new)
            self._conn.execute("""
                insert into nav_data
                select * from df_new
                on conflict do update set
                  "Net Asset Value" = excluded."Net Asset Value",
                  "Fund House" = excluded."Fund House"
            """)
            self._conn.unregister("df_new")
        else:
            logging.info("No records fetched, hence continue")

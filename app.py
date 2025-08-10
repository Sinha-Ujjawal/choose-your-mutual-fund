import logging
import os
from datetime import date
from typing import Dict, List, Union

import numpy as np
import pandas as pd
import streamlit as st

import mf_data_db

log_level = logging.INFO
if os.environ.get("DEBUG") == "1":
    log_level = logging.DEBUG

logging.basicConfig(level=log_level, format="%(asctime)s - %(levelname)s - %(message)s")


SCHEME_TYPE_INDEX_FUNDS = "Open Ended Schemes ( Other Scheme - Index Funds )"
SCHEME_TYPE_FLEXI_CAP_FUNDS = "Open Ended Schemes ( Equity Scheme - Flexi Cap Fund )"
SCHEME_TYPE_MULTI_CAP_FUNDS = "Open Ended Schemes ( Equity Scheme - Multi Cap Fund )"
SCHEME_TYPE_LARGE_AND_MID_CAP_FUNDS = (
    "Open Ended Schemes ( Equity Scheme - Large & Mid Cap Fund )"
)
SCHEME_TYPE_LARGE_CAP_FUNDS = "Open Ended Schemes ( Equity Scheme - Large Cap Fund )"
SCHEME_TYPE_MID_CAP_FUNDS = "Open Ended Schemes ( Equity Scheme - Mid Cap Fund )"
SCHEME_TYPE_SMALL_CAP_FUNDS = "Open Ended Schemes ( Equity Scheme - Small Cap Fund )"


if "mf_data_db.Reader" not in st.session_state:
    st.session_state["mf_data_db.Reader"] = mf_data_db.Reader()

reader = st.session_state["mf_data_db.Reader"]

if "unique_scheme_types" not in st.session_state:
    st.session_state["unique_scheme_types"] = [
        SCHEME_TYPE_INDEX_FUNDS,
        SCHEME_TYPE_FLEXI_CAP_FUNDS,
        SCHEME_TYPE_MULTI_CAP_FUNDS,
        SCHEME_TYPE_LARGE_AND_MID_CAP_FUNDS,
        SCHEME_TYPE_LARGE_CAP_FUNDS,
        SCHEME_TYPE_MID_CAP_FUNDS,
        SCHEME_TYPE_SMALL_CAP_FUNDS,
    ]

PERIOD = 10
ROLLING_PERIOD = 5

PERIOD_CAGR_COL = f"CAGR ({PERIOD} Yr.)"
MIN_ROLLING_PERIOD_CAGR_COL = f"Min. Rolling CAGR ({ROLLING_PERIOD} Yr.)"
MAX_ROLLING_PERIOD_CAGR_COL = f"Max. Rolling CAGR ({ROLLING_PERIOD} Yr.)"
AVG_ROLLING_PERIOD_CAGR_COL = f"Avg. Rolling CAGR ({ROLLING_PERIOD} Yr.)"
MED_ROLLING_PERIOD_CAGR_COL = f"Median Rolling CAGR ({ROLLING_PERIOD} Yr.)"


@st.cache_data
def load_mfs_data(scheme_type: str, addnl_filters: str) -> pd.DataFrame:
    df = reader.fetch_mfs_in_period(
        scheme_type=scheme_type,
        period_in_years=PERIOD,
        addnl_filters=addnl_filters,
    )
    date_range = pd.DataFrame(
        {
            "Date": pd.date_range(
                start=df["Start Date"].iloc[0], end=df["End Date"].iloc[0]
            ).date
        }
    )

    def calc_rolling_returns(
        navs_with_dates: List[Dict[str, Union[date, float]]],
    ) -> List[float]:
        df_navs_with_dates = date_range.merge(
            pd.DataFrame.from_records(navs_with_dates),
            how="left",
            on="Date",
        )
        df_navs_with_dates = df_navs_with_dates.sort_values("Date")
        df_navs_with_dates["NAV"] = df_navs_with_dates["NAV"].ffill()
        df_navs_with_dates = df_navs_with_dates.set_index("Date")
        returns = []
        navs = df_navs_with_dates["NAV"].values
        for i in range(len(navs) - ROLLING_PERIOD * 365):
            s, e = navs[i], navs[i + ROLLING_PERIOD * 365 - 1]
            returns.append(((e / s) ** (1 / ROLLING_PERIOD)) - 1)
        return np.array(returns)

    df[PERIOD_CAGR_COL] = df["CAGR"]
    rolling_returns = df["NAVs With Dates"].apply(calc_rolling_returns)
    df[AVG_ROLLING_PERIOD_CAGR_COL] = rolling_returns.apply(lambda xs: xs.mean())
    df[MED_ROLLING_PERIOD_CAGR_COL] = rolling_returns.apply(np.median)
    df[MIN_ROLLING_PERIOD_CAGR_COL] = rolling_returns.apply(lambda xs: xs.min())
    df[MAX_ROLLING_PERIOD_CAGR_COL] = rolling_returns.apply(lambda xs: xs.max())
    return df


def main():
    st.title("Choose Your Mutual Fund")
    st.markdown("""
    This is a tool that helps you select MFs based on scheme type. It uses the [algorithm](https://en.wikipedia.org/wiki/Algorithm) discussed by [Neeraj Arora](https://www.youtube.com/@NeerajArora) in his [Mutual Funds Masterclass Package](https://academy.learnn.club/courses/Mutual-Funds-Masterclass-Package-6850a5eb70a6da476de39185) class.
    """)
    scheme_type = st.selectbox(
        "Select Scheme Type", options=st.session_state["unique_scheme_types"]
    )
    top_k = st.selectbox(
        "Select Top K MFs",
        options=range(3, 8),
        format_func=lambda k: f"k={k}",
    )
    addnl_filters = "and not regexp_matches(\"Scheme Name\", '.*\\bIDCW\\b.*', 'i')"
    if scheme_type != SCHEME_TYPE_INDEX_FUNDS:
        addnl_filters += (
            "\nand regexp_matches(\"Scheme Name\", '.*\\bDIRECT\\b.*', 'i')"
        )
    df_mfs = load_mfs_data(scheme_type, addnl_filters)
    df_mfs = (
        df_mfs.sort_values([PERIOD_CAGR_COL], ascending=False)
        .head(top_k)
        .reset_index(False)
    )
    df_mfs["Start NAV"] = df_mfs["Start NAV"].round(2)
    df_mfs["End NAV"] = df_mfs["End NAV"].round(2)
    for cagr_col in [
        PERIOD_CAGR_COL,
        AVG_ROLLING_PERIOD_CAGR_COL,
        MED_ROLLING_PERIOD_CAGR_COL,
        MIN_ROLLING_PERIOD_CAGR_COL,
        MAX_ROLLING_PERIOD_CAGR_COL,
    ]:
        df_mfs[cagr_col] = (df_mfs[cagr_col] * 100).round(2)
    st.text(
        f"Top {top_k} MFs ordered by last {PERIOD} years trailing returns `{PERIOD_CAGR_COL}`"
    )
    st.dataframe(
        df_mfs[
            [
                "Scheme Name",
                "Start Date",
                "Start NAV",
                "End Date",
                "End NAV",
                PERIOD_CAGR_COL,
                AVG_ROLLING_PERIOD_CAGR_COL,
                MED_ROLLING_PERIOD_CAGR_COL,
                MIN_ROLLING_PERIOD_CAGR_COL,
                MAX_ROLLING_PERIOD_CAGR_COL,
            ]
        ]
    )


if __name__ == "__main__":
    main()

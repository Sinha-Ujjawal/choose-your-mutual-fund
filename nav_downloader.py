import argparse
import asyncio
import io
import logging
import os
from datetime import date, datetime, timedelta

import aiohttp
import pandas as pd
from tqdm import tqdm

log_level = logging.INFO
if os.environ.get("DEBUG") == "1":
    log_level = logging.DEBUG

logging.basicConfig(level=log_level, format="%(asctime)s - %(levelname)s - %(message)s")

DATE_FORMAT = "%d-%b-%Y"


def clean(df_mfs: pd.DataFrame) -> pd.DataFrame:
    df_mfs = df_mfs.copy()
    df_mfs = df_mfs[df_mfs["Scheme Code"].str.strip() != ""]

    # Populating Scheme type
    row_is_scheme_type = df_mfs["Scheme Code"].str.match(
        "^Open Ended Schemes*|^Close Ended Schemes*|^Interval Fund Schemes*"
    )
    df_mfs.loc[row_is_scheme_type, "Scheme Type"] = df_mfs[row_is_scheme_type][
        "Scheme Code"
    ]
    df_mfs["Scheme Type"] = df_mfs["Scheme Type"].ffill()

    # Populating Fund House
    row_is_mf = df_mfs["Scheme Code"].str.match("^\d+$")
    df_mfs.loc[~row_is_mf, "Fund House"] = df_mfs[~row_is_mf]["Scheme Code"]
    df_mfs["Fund House"] = df_mfs["Fund House"].ffill()

    # Fixing NAV
    df_mfs["Net Asset Value"] = pd.to_numeric(
        df_mfs["Net Asset Value"], errors="coerce"
    )
    if "Repurchase Price" in df_mfs.columns:
        df_mfs["Repurchase Price"] = pd.to_numeric(
            df_mfs["Repurchase Price"], errors="coerce"
        )
    if "Sale Price" in df_mfs.columns:
        df_mfs["Sale Price"] = pd.to_numeric(df_mfs["Sale Price"], errors="coerce")

    # Parsing Date
    datestamp = pd.to_datetime(df_mfs["Date"], format=DATE_FORMAT)
    df_mfs["Date"] = datestamp.dt.date

    return df_mfs[row_is_mf & (~df_mfs["Net Asset Value"].isna())]


async def load_single_period(
    session: aiohttp.ClientSession,
    start: str,
    end: str,
    semaphore: asyncio.Semaphore,
):
    """Download data for a single period"""
    async with semaphore:
        try:
            url = f"https://portal.amfiindia.com/DownloadNAVHistoryReport_Po.aspx?frmdt={start}&todt={end}"
            logging.info(f"Calling GET on {url=}")
            async with session.get(url) as response:
                if response.status == 200:
                    content = await response.text()
                    df_mfs = pd.read_csv(io.StringIO(content), sep=";", dtype="str")
                    return clean(df_mfs)
        except Exception as e:
            logging.error(f"Error downloading {start} to {end}: {e}")
        return pd.DataFrame()


def load_nav_historical(
    start: date,
    end: date,
    window_size_in_days: int = 20,
    max_concurrent: int = 5,
) -> pd.DataFrame:
    async def _download_async():
        window_size = timedelta(days=window_size_in_days)
        curr = start
        periods = []
        while curr <= end:
            s, e = (
                curr.strftime(DATE_FORMAT),
                min(end, curr + window_size).strftime(DATE_FORMAT),
            )
            periods.append([s, e])
            curr += window_size + timedelta(days=1)

        # Create semaphore to limit concurrent requests
        semaphore = asyncio.Semaphore(max_concurrent)

        async with aiohttp.ClientSession() as session:
            tasks = [load_single_period(session, s, e, semaphore) for s, e in periods]

            dfs = []
            for task in tqdm(
                asyncio.as_completed(tasks),
                total=len(tasks),
                desc="Downloading NAV data",
            ):
                df = await task
                if not df.empty:
                    dfs.append(df)

        return pd.concat(dfs) if dfs else pd.DataFrame()

    return asyncio.run(_download_async())


def load_last_n_days(n: int) -> pd.DataFrame:
    end = date.today()
    start = end - timedelta(days=n)
    return load_nav_historical(start, end)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start",
        type=lambda s: datetime.strptime(s, DATE_FORMAT).date,
        help=f"Start Date in {DATE_FORMAT} format",
        required=False,
        default=None,
    )
    parser.add_argument(
        "--end",
        type=lambda s: datetime.strptime(s, DATE_FORMAT).date,
        help=f"End Date in {DATE_FORMAT} format",
        required=False,
        default=date.today(),
    )
    parser.add_argument(
        "--look-back",
        type=int,
        help="Look back in days",
        required=False,
        default=365 * 5,
    )
    parser.add_argument(
        "--out",
        type=str,
        help="Output path where to save the downloaded data as parquet",
        required=True,
    )
    args = parser.parse_args()
    end = args.end
    if args.start:
        start = args.start
    else:
        start = end - timedelta(days=args.look_back)
    start_str, end_str = start.strftime(DATE_FORMAT), end.strftime(DATE_FORMAT)
    logging.info(f"Downloading data between {start_str} - {end_str}...")
    df = load_nav_historical(start, end)
    logging.info(f"Downloaded data between {start_str} - {end_str}")
    logging.info(f"Saving downloaded data to: {args.out} as Parquet...")
    df.to_parquet(args.out, partition_cols=["Scheme Type", "Year", "Month"])
    logging.info(f"Saved downloaded data to: {args.out} as CSV")


if __name__ == "__main__":
    main()

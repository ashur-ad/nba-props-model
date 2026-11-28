"""Turn raw sportsbook prices into one fair market probability per prop.

Steps:
  1. Pair each book's Over and Under at the same line.
  2. Remove the book's margin ("de-vig"). Default: multiplicative
     (p_over = q_over / (q_over + q_under)); the power method is also provided.
  3. Consensus: the most common line across books, and the average de-vigged
     P(over) of the books posting that line.
  4. Match player names and game dates to the nba_api game logs.
Output: data/odds/market.parquet (consensus) and data/odds/offers.parquet (every book's two-way price).
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
STAT_OF = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST"}
ALIASES = {  # odds-feed spelling -> nba_api spelling, normalized form; extend as misses appear
    "nic claxton": "nicolas claxton",
    "herb jones": "herbert jones",
    "cam johnson": "cameron johnson",
    "bones hyland": "nahshon hyland",
    "carlton carrington": "bub carrington",
    "ron holland": "ronald holland",
    "vincent williams": "vince williams",
    "moe wagner": "moritz wagner",
    "james huff": "jay huff",
    "kenyon martin": "kj martin",
    "bj boston": "brandon boston",
    "mohamed bamba": "mo bamba",
}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'`]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return ALIASES.get(s, s)


def implied(price):
    price = np.asarray(price, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(price > 0, 100 / (price + 100), -price / (-price + 100))


def decimal(price):
    price = np.asarray(price, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(price > 0, 1 + price / 100, 1 + 100 / -price)


def power_devig(q_over, q_under):
    """Find k with q_over^k + q_under^k = 1; fair p_over = q_over^k."""
    out = np.empty(len(q_over))
    for i, (a, b) in enumerate(zip(q_over, q_under)):
        try:
            k = brentq(lambda k: a ** k + b ** k - 1, 0.5, 3.0)
            out[i] = a ** k
        except ValueError:
            out[i] = a / (a + b)
    return out


def build():
    raw = pd.read_parquet(ROOT / "data" / "odds" / "props.parquet")
    raw = raw[raw.market.isin(STAT_OF) & raw.line.notna() & raw.side.isin(["Over", "Under"])]
    raw["STAT"] = raw.market.map(STAT_OF)
    raw["GAME_DATE"] = (pd.to_datetime(raw.commence_time, utc=True)
                        .dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize())
    raw["NAME"] = raw.player.map(norm)
    key = ["snapshot", "event_id", "GAME_DATE", "book", "STAT", "NAME", "line"]
    two = raw.pivot_table(index=key, columns="side", values="price", aggfunc="last").dropna().reset_index()
    two = two.rename(columns={"Over": "over_price", "Under": "under_price"})
    qo, qu = implied(two.over_price), implied(two.under_price)
    two["hold"] = qo + qu - 1
    two["p_over_mult"] = qo / (qo + qu)
    two["p_over_pow"] = power_devig(qo, qu)
    two = two[(two.hold > -0.02) & (two.hold < 0.25)]  # drop garbage quotes

    # consensus per prop: modal line, then mean fair probability at that line
    g = two.groupby(["snapshot", "event_id", "GAME_DATE", "STAT", "NAME"])
    modal = g.line.agg(lambda s: s.value_counts().index[0]).rename("mkt_line")
    two = two.join(modal, on=["snapshot", "event_id", "GAME_DATE", "STAT", "NAME"])
    at = two[two.line == two.mkt_line]
    mkt = at.groupby(["snapshot", "event_id", "GAME_DATE", "STAT", "NAME"]).agg(
        mkt_line=("line", "first"), mkt_p_over=("p_over_mult", "mean"),
        mkt_p_over_pow=("p_over_pow", "mean"), n_books=("book", "nunique"),
        mean_hold=("hold", "mean")).reset_index()

    # match to box scores
    logs = pd.concat(pd.read_parquet(f) for f in (ROOT / "data" / "raw").glob("player_logs_*.parquet"))
    logs["GAME_DATE"] = pd.to_datetime(logs.GAME_DATE)
    logs["NAME"] = logs.PLAYER_NAME.map(norm)
    ids = logs[["GAME_DATE", "NAME", "PLAYER_ID", "GAME_ID"]].drop_duplicates(["GAME_DATE", "NAME"])
    mkt = mkt.merge(ids, on=["GAME_DATE", "NAME"], how="left")
    two = two.merge(ids, on=["GAME_DATE", "NAME"], how="left")
    miss = mkt[mkt.PLAYER_ID.isna()]
    print(f"props: {len(mkt):,}  matched {mkt.PLAYER_ID.notna().mean():.1%}  "
          f"(unmatched usually = player did not play, prop voided)")
    print("most common unmatched names:", miss.NAME.value_counts().head(12).to_dict())
    mkt.to_parquet(ROOT / "data" / "odds" / "market.parquet", index=False)
    two.to_parquet(ROOT / "data" / "odds" / "offers.parquet", index=False)
    return mkt, two


if __name__ == "__main__":
    build()

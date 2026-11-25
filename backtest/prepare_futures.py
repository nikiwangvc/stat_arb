"""Build the five futures pairs' inputs and signals from the Databento files already in the repo.

No new data is bought. The script stitches the three local chunks per root
(2016-2022 batch .dbn.zst, 2023-2026-04 .csv.gz, 2026-04-11 onward .dbn.zst; GC and SI are one
batch), then calls the repository's own functions unchanged:
  scripts.download_databento.prepare  -> data/databento/<pair>_2016-01-01_2026-11-24/{prices.csv,rolls.csv,pairs.yaml}
  scripts.run_pipeline.run_pipeline   -> results/futures_2026-11-23/<pair>/{signals.csv,leg_prices.csv,model_metadata.json}
Training ends 2022-12-31, the same split as the equity pairs.

    python3 -m backtest.prepare_futures

翻译：用仓库里已有的 Databento 数据（不再花钱）拼接每个品种的三段数据，然后原封不动地调用仓库自己的
prepare 和 run_pipeline 函数，生成 5 个期货配对的价格和信号。训练截止 2022-12-31，与股票配对相同。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts.download_databento import prepare
from scripts.run_pipeline import run_pipeline

BATCH = Path("data/databento/daily_2016_2026-11-23")
DEF_COLS = ["instrument_id", "raw_symbol", "instrument_class", "expiration", "unit_of_measure_qty",
            "currency", "min_price_increment"]
BAR_COLS = ["ts_event", "rtype", "publisher_id", "instrument_id", "open", "high", "low", "close", "volume"]
PAIRS = {"GC_GC2": ["GC"], "GC_SI": ["GC", "SI"], "CL_HO": ["CL", "HO"], "HO_HO2": ["HO"], "ZW_ZS": ["ZW", "ZS"]}
CHUNKS = {
    "GC": [BATCH / "GC_2016-01-01_2026-11-24"],
    "SI": [BATCH / "SI_2016-01-01_2026-11-24"],
    "CL": [BATCH / "CL_HO_2016-01-01_2023-01-01", "data/databento_pdf14/CL", BATCH / "CL_HO_2026-04-11_2026-11-24"],
    "HO": [BATCH / "CL_HO_2016-01-01_2023-01-01", "data/databento_pdf14/HO", BATCH / "CL_HO_2026-04-11_2026-11-24"],
    "ZW": [BATCH / "ZS_ZW_2016-01-01_2023-01-01", "data/databento_commodities/ZW/chunks_v2", BATCH / "ZS_ZW_2026-04-11_2026-11-24"],
    "ZS": [BATCH / "ZS_ZW_2016-01-01_2023-01-01", "data/databento_commodities/ZS/chunks_v2", BATCH / "ZS_ZW_2026-04-11_2026-11-24"],
}
# Liquid listed months only. Thin serial months often have no trade on a given day, which the
# repository's strict alignment (correctly) rejects. 只用流动性好的月份合约，冷门月份经常当天没有成交。
ACTIVE_MONTHS = {"GC": "GJMQVZ", "SI": "HKNUZ", "CL": "FGHJKMNQUVXZ", "HO": "FGHJKMNQUVXZ",
                 "ZW": "HKNUZ", "ZS": "FHKNQUX"}
TRAIN_END = "2022-12-31"
OUT = Path("results/futures_2026-11-23")


def _root_mask(raw_symbol: pd.Series, root: str) -> pd.Series:
    return raw_symbol.astype(str).str.fullmatch(rf"{root}[{ACTIVE_MONTHS[root]}]\d{{1,4}}")


CACHE = Path("backtest/.cache")   # filtered copies so the large CL/HO definition file is read once


def load_chunk(path: Path, root: str):
    path = Path(path)
    cached = CACHE / f"{path.name}_{root}.pkl"
    if cached.exists():
        return pd.read_pickle(cached)
    defs, bars = _read_chunk(path, root)
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.to_pickle((defs, bars), cached)
    return defs, bars


def _read_chunk(path: Path, root: str):
    if (path / "definition.dbn.zst").exists():
        import databento as db
        parts = []
        for df in db.DBNStore.from_file(path / "definition.dbn.zst").to_df(map_symbols=False, count=500_000):
            df = df.loc[df.instrument_class.eq("F"), DEF_COLS]
            parts.append(df[_root_mask(df.raw_symbol, root)])
        defs = pd.concat(parts)
        bars = db.DBNStore.from_file(path / "ohlcv-1d.dbn.zst").to_df(map_symbols=False)
    else:
        d = pd.read_csv(next(path.glob("definition_*.csv.gz")), usecols=["ts_recv", *DEF_COLS])
        d = d[d.instrument_class.eq("F") & _root_mask(d.raw_symbol, root)]
        d.index = pd.to_datetime(d.pop("ts_recv"), utc=True).rename("ts_recv")
        d["expiration"] = pd.to_datetime(d.expiration, utc=True)
        defs = d
        b = pd.read_csv(next(path.glob("ohlcv-1d_*.csv.gz")), usecols=BAR_COLS)
        b["ts_event"] = pd.to_datetime(b.ts_event, utc=True)
        bars = b.set_index(b.ts_event.rename(None))
    bars = bars[bars.instrument_id.isin(defs.instrument_id.unique())]
    return defs, bars


def _split_reused_ids(defs, bars, root):
    """The exchange recycles numeric instrument IDs over ten years (e.g. one ID was CLZ6 in 2016 and
    another contract later). Give each (ID, symbol) its own ID and send each bar to the contract that
    was live on that date. Untouched IDs keep their original number.
    交易所十年间会重复使用同一个数字 ID（不同年份对应不同合约）。给每个 (ID, 合约代码) 分配独立 ID，
    每根日线按日期分给当时有效的那个合约。没有重复的 ID 保持不变。"""
    defs = defs.copy()
    # Case 1: same ID and same expiry month, only the symbol text changed (CLN29 -> CLN9 once the contract
    # is less than ten years out). It is ONE contract: keep the latest symbol.
    # 情况 1：同一个 ID、同一个到期月份，只是代码写法变了（CLN29 -> CLN9），是同一个合约，统一用最新写法。
    defs["_m"] = defs.expiration.dt.strftime("%Y-%m")
    for (i, m), g in defs.groupby(["instrument_id", "_m"]):
        if g.raw_symbol.nunique() > 1:
            print(f"  note {root}: ID {i} renamed {', '.join(g.raw_symbol.unique())} (same contract, "
                  f"expiry {m}) -> {g.raw_symbol.iloc[-1]}")
    defs["raw_symbol"] = defs.groupby(["instrument_id", "_m"]).raw_symbol.transform("last")
    defs = defs.drop(columns="_m")
    # Case 2: same ID, different contracts (different expiry months) -> split below.
    # 情况 2：同一个 ID 对应不同到期月份的合约 -> 下面拆开。
    n_sym = defs.groupby("instrument_id").raw_symbol.nunique()
    reused = n_sym[n_sym > 1].index
    if not len(reused):
        return defs, bars
    bars = bars.copy()
    new_bar_id = bars.instrument_id.copy()
    keep = pd.Series(True, index=range(len(bars)))
    bar_t = pd.Series(bars.index, index=range(len(bars)))
    for i in reused:
        d = defs[defs.instrument_id == i]
        spans = (pd.DataFrame({"t": d.index.to_series(), "s": d.raw_symbol, "e": d.expiration})
                 .reset_index(drop=True)
                 .groupby("s").agg(start=("t", "min"), end=("e", "max")).sort_values("start"))
        mask_b = (bars.instrument_id == i).values
        idx = bar_t[mask_b]
        assigned = pd.Series(np.nan, index=idx.index)
        for k, (sym, row) in enumerate(spans.iterrows(), start=1):
            nid = int(i) * 100 + k
            defs.loc[(defs.instrument_id == i) & (defs.raw_symbol == sym), "instrument_id"] = nid
            live = (idx >= row.start.normalize()) & (idx <= row.end)
            assigned[live & assigned.isna()] = nid
        new_bar_id.iloc[np.flatnonzero(mask_b)] = assigned.fillna(-1).astype("int64").values
        keep[assigned.index[assigned.isna()]] = False
        print(f"  note {root}: instrument ID {i} was reused for {', '.join(spans.index)}; split into separate "
              f"contracts ({int(assigned.isna().sum())} unassignable bars dropped)")
    bars["instrument_id"] = new_bar_id.values
    return defs, bars[keep.values]


def load_root(root: str):
    defs, bars = zip(*(load_chunk(p, root) for p in CHUNKS[root]))
    defs = pd.concat(defs).sort_index()
    bars = pd.concat(bars).sort_index()
    defs, bars = _split_reused_ids(defs, bars, root)
    # Some definitions restate the expiry time or date of the SAME contract (e.g. GCX1 18:30 -> 17:30 UTC).
    # Use the latest statement, which is what the exchange finally applied, and report it.
    # 同一个合约的到期时间/日期被交易所更新过（如 GCX1 改了一小时），统一用最新的一次，并打印出来。
    days = defs.groupby("instrument_id").expiration.agg(lambda s: s.dt.date.nunique())
    for i in days[days > 1].index:
        d = defs[defs.instrument_id == i]
        print(f"  note {root}: {d.raw_symbol.iloc[-1]} expiry restated "
              f"{sorted(set(d.expiration.dt.date.astype(str)))} -> using {d.expiration.iloc[-1].date()}")
    defs["expiration"] = defs.groupby("instrument_id").expiration.transform("last")
    # chunks meet at UTC-day boundaries; keep one bar per instrument and day
    key = pd.DataFrame({"t": bars.index, "i": bars.instrument_id.values})
    bars = bars[~key.duplicated().values]
    # UTC Saturday/Sunday bars hold only the first hour of the Sunday-evening session; drop them.
    # 周六/周日的 UTC 日线只包含周日晚上开盘的一小段，去掉。
    bars = bars[bars.index.dayofweek < 5]
    # A bar dated before its contract's first definition could not have been known at the time
    # (usually the listing day of a far-dated contract). Drop it, as the repository's check requires.
    # 合约定义出现之前的日线（通常是远月合约上市当天），当时无法得知，按仓库的检查要求去掉。
    first_seen = pd.Series(defs.index, index=defs.index).groupby(defs.instrument_id.values).min()
    fs = bars.instrument_id.map(first_seen)
    early = (fs >= bars.index + pd.Timedelta(days=1)).values
    if early.any():
        ex = bars[early].assign(first_def=fs[early].values).head(3)
        print(f"  note {root}: dropped {int(early.sum())} bars dated before their contract's first definition, "
              f"e.g. ID {ex.instrument_id.tolist()} on {[str(t.date()) for t in ex.index]}")
        bars = bars[~early]
    return defs, bars


def main(pairs=None):
    config = yaml.safe_load(Path("config/pairs.yaml").read_text())
    cache = {}
    for pair in pairs or PAIRS:
        roots = PAIRS[pair]
        for r in roots:
            if r not in cache:
                cache[r] = load_root(r)
                print(f"{r}: {cache[r][1].instrument_id.nunique()} contracts, {len(cache[r][1])} bars, "
                      f"{cache[r][1].index.min().date()} -> {cache[r][1].index.max().date()}", flush=True)
        defs = pd.concat([cache[r][0] for r in roots]).sort_index()
        bars = pd.concat([cache[r][1] for r in roots]).sort_index()
        directory = Path("data/databento") / f"{pair}_2016-01-01_2026-11-24"
        directory.mkdir(parents=True, exist_ok=True)
        prepare(directory, defs, bars, yaml.safe_load(yaml.safe_dump(config)), pair)
        run_pipeline(directory / "prices.csv", directory / "pairs.yaml", pair, TRAIN_END, OUT / pair)
        print(f"{pair}: signals written to {OUT / pair}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or None)

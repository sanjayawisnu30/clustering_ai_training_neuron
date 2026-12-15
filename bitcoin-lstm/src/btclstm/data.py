"""Muat dan bersihkan data harga Bitcoin (format CSV dari yfinance atau CSV bersih)."""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

from btclstm.config import PRICE_COLUMNS, REQUIRED_COLUMNS, Paths

MIN_ROWS = 100


def load_raw(path: Path) -> pd.DataFrame:
    """Baca CSV apa adanya."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"dataset tidak ditemukan: {path}. Letakkan bitcoin_historical.csv di folder dataset/ "
            "atau jalankan `btclstm update` (butuh paket yfinance)."
        )
    return pd.read_csv(path)


def clean_prices(raw: pd.DataFrame, min_rows: int = MIN_ROWS) -> pd.DataFrame:
    """Bersihkan data mentah menjadi tabel harian ``Date, Open, High, Low, Close, Volume``.

    Menangani CSV yfinance (kolom pertama bernama ``Price`` dan dua baris header tambahan
    ``Ticker`` dan ``Date``) maupun CSV yang sudah bersih. Baris dengan tanggal tidak valid
    dibuang, tanggal duplikat diambil yang terakhir, dan hasilnya diurutkan menurut tanggal.
    ``min_rows`` adalah jumlah baris minimal yang diterima.
    """
    df = raw.rename(columns={"Price": "Date"}).copy()
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"kolom wajib tidak ada: {missing}")
    df = df[list(REQUIRED_COLUMNS)]
    df["Date"] = pd.to_datetime(df["Date"], format="ISO8601", errors="coerce")
    df = df.dropna(subset=["Date"])  # membuang baris header ekstra (Ticker, Date)
    for col in (*PRICE_COLUMNS, "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=list(PRICE_COLUMNS))
    df = df.drop_duplicates("Date", keep="last").sort_values("Date").reset_index(drop=True)
    if len(df) < min_rows:
        raise ValueError(f"data terlalu sedikit ({len(df)} baris, minimal {min_rows})")
    if (df[list(PRICE_COLUMNS)] <= 0).any().any():
        raise ValueError("harga <= 0 ditemukan; data tidak valid untuk log-return")
    return df


def load_prices(paths: Paths | None = None) -> pd.DataFrame:
    """Muat dan bersihkan data harga dari ``dataset/``."""
    paths = paths or Paths()
    return clean_prices(load_raw(paths.prices_csv))


def _from_yfinance(data: pd.DataFrame) -> pd.DataFrame:
    """Ubah hasil ``yfinance.download`` (kolom bertingkat atau biasa) menjadi tabel mentah."""
    frame = data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.reset_index()
    frame = frame.rename(columns={frame.columns[0]: "Date"})
    return frame[[c for c in REQUIRED_COLUMNS if c in frame.columns]]


def fetch_yfinance(start: str, end: str | None = None, ticker: str = "BTC-USD") -> pd.DataFrame:
    """Unduh data harian dari yfinance (opsional: paket ``yfinance`` harus terpasang)."""
    try:
        import yfinance as yf
    except ImportError as err:  # pragma: no cover - bergantung pada lingkungan
        raise RuntimeError(
            "paket yfinance belum terpasang. Pasang dengan `pip install yfinance`, atau letakkan "
            "CSV terbaru secara manual di dataset/."
        ) from err
    data = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if data is None or len(data) == 0:
        raise ValueError(f"yfinance tidak mengembalikan data untuk {ticker} sejak {start}")
    return _from_yfinance(data)


def update_csv(paths: Paths | None = None, end: str | None = None) -> pd.DataFrame:
    """Tambahkan data terbaru ke CSV (mengunduh dari hari terakhir yang ada) dan tulis ulang."""
    paths = paths or Paths()
    current = load_prices(paths)
    start = (current["Date"].max() - timedelta(days=1)).strftime("%Y-%m-%d")
    fresh = clean_prices(fetch_yfinance(start, end), min_rows=1)
    merged = (
        pd.concat([current, fresh], ignore_index=True)
        .drop_duplicates("Date", keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )
    paths.dataset_dir.mkdir(parents=True, exist_ok=True)
    merged.to_csv(paths.prices_csv, index=False)
    added = len(merged) - len(current)
    print(f"{added} baris baru; data sampai {merged['Date'].max().date()}", file=sys.stderr)
    return merged

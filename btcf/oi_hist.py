"""30+ days of 4h open interest from OKX (BTC, ETH perps).
Writes data/oi_4h_{COIN}.csv with ts, oi_contracts, oi_coin, oi_usd."""
import csv, os, time
from btcf.derivs import _get, COINS

def fetch(inst, days=40):
    rows, end = {}, ""
    stop = (time.time() - days * 86400) * 1000
    for _ in range(10):
        data = _get(f"/api/v5/rubik/stat/contracts/open-interest-history?instId={inst}&period=4H&limit=100"
                    + (f"&end={end}" if end else ""))
        if not data:
            break
        for r in data:
            rows[int(r[0])] = r
        oldest = min(int(r[0]) for r in data)
        if oldest <= stop:
            break
        end = str(oldest)
        time.sleep(0.3)
    return [rows[k] for k in sorted(rows)]

def main():
    os.makedirs("data", exist_ok=True)
    for coin in ("BTC", "ETH"):
        rows = fetch(COINS[coin])
        with open(f"data/oi_4h_{coin}.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["ts", "oi_contracts", "oi_coin", "oi_usd"])
            for r in rows:
                w.writerow([int(r[0]) // 1000, r[1], r[2], r[3]])
        print(coin, len(rows), "rows")

if __name__ == "__main__":
    main()

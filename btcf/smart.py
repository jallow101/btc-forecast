"""Smart-money tracker (free public data, no keys).

1. Hyperliquid: every position is public. Take the most profitable traders
   (30-day PnL, account >= $1M, positive all-time PnL) and read their open
   BTC/ETH/SOL positions: net long/short, average entry, leverage.
2. OKX top traders: long/short ratio of the largest accounts vs all accounts.
3. Coinbase premium: Coinbase BTC-USD vs OKX BTC-USDT (US spot demand).
4. Taker flow: aggressive buy minus sell volume, spot vs perps (OKX).

Writes out/trades/smart.json and appends a row per run to
out/trades/smart_log.csv so we can backtest these signals later.
"""
import csv
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from .derivs import _get as okx

OUT = Path("out/trades")
UA = {"User-Agent": "btc-forecast/1.0", "Content-Type": "application/json"}
COINS = ("BTC", "ETH", "SOL")
TOP_N = 50
MIN_ACCOUNT = 1_000_000
FRESH = 0.05


def _http(url, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _perf(row, window):
    for w, v in row.get("windowPerformances", []):
        if w == window:
            return float(v.get("pnl") or 0), float(v.get("roi") or 0)
    return 0.0, 0.0


def hyperliquid():
    lb = _http("https://stats-data.hyperliquid.xyz/Mainnet/leaderboard", timeout=60)["leaderboardRows"]
    cand = []
    for r in lb:
        acct = float(r.get("accountValue") or 0)
        m_pnl, m_roi = _perf(r, "month")
        a_pnl, _ = _perf(r, "allTime")
        if acct >= MIN_ACCOUNT and m_pnl > 0 and a_pnl > 0:
            cand.append((m_pnl, r["ethAddress"], acct, m_roi))
    cand.sort(reverse=True)
    top = cand[:TOP_N]
    agg = {c: {"long_usd": 0.0, "short_usd": 0.0, "n_long": 0, "n_short": 0,
               "long_entry_w": 0.0, "short_entry_w": 0.0, "lev_w": 0.0,
               "fresh_long_usd": 0.0, "fresh_short_usd": 0.0, "fresh_n_long": 0, "fresh_n_short": 0} for c in COINS}
    mids = _http("https://api.hyperliquid.xyz/info", {"type": "allMids"})
    traders = []
    for m_pnl, addr, acct, m_roi in top:
        try:
            st = _http("https://api.hyperliquid.xyz/info", {"type": "clearinghouseState", "user": addr})
        except Exception:
            continue
        pos = []
        for ap in st.get("assetPositions", []):
            p = ap.get("position", {})
            c = p.get("coin")
            if c not in agg:
                continue
            szi = float(p.get("szi") or 0)
            if szi == 0:
                continue
            val = abs(float(p.get("positionValue") or 0))
            entry = float(p.get("entryPx") or 0)
            lev = float((p.get("leverage") or {}).get("value") or 0)
            a = agg[c]
            side = "long" if szi > 0 else "short"
            a[f"{side}_usd"] += val
            a[f"n_{side}"] += 1
            a[f"{side}_entry_w"] += entry * val
            a["lev_w"] += lev * val
            mid = float(mids.get(c) or 0)
            if mid and abs(entry / mid - 1) <= FRESH:          # opened near today's price = current intent
                a[f"fresh_{side}_usd"] += val
                a[f"fresh_n_{side}"] += 1
            pos.append({"coin": c, "side": side, "usd": round(val), "entry": entry, "lev": lev,
                        "liq": float(p["liquidationPx"]) if p.get("liquidationPx") else None})
        traders.append({"addr": addr[:6] + "…" + addr[-4:], "account": round(acct), "pnl_30d": round(m_pnl),
                        "roi_30d": round(m_roi * 100, 1), "positions": pos})
        time.sleep(0.15)
    out = {}
    for c, a in agg.items():
        tot = a["long_usd"] + a["short_usd"]
        out[c] = {
            "long_usd": round(a["long_usd"]), "short_usd": round(a["short_usd"]),
            "n_long": a["n_long"], "n_short": a["n_short"],
            "net_long_pct": round((a["long_usd"] - a["short_usd"]) / tot * 100, 1) if tot else 0.0,
            "avg_long_entry": round(a["long_entry_w"] / a["long_usd"], 2) if a["long_usd"] else None,
            "avg_short_entry": round(a["short_entry_w"] / a["short_usd"], 2) if a["short_usd"] else None,
            "avg_lev": round(a["lev_w"] / tot, 1) if tot else None,
            "fresh_long_usd": round(a["fresh_long_usd"]), "fresh_short_usd": round(a["fresh_short_usd"]),
            "fresh_n_long": a["fresh_n_long"], "fresh_n_short": a["fresh_n_short"],
            "fresh_net_pct": round((a["fresh_long_usd"] - a["fresh_short_usd"]) / ft * 100, 1) if (ft := a["fresh_long_usd"] + a["fresh_short_usd"]) else None,
        }
    return {"traders_checked": len(traders), "by_coin": out, "traders": traders}


def okx_top(coin):
    inst = f"{coin}-USDT-SWAP"
    res = {}
    for key, path in (("top_pos_ratio", "long-short-position-ratio-contract-top-trader"),
                      ("top_acct_ratio", "long-short-account-ratio-contract-top-trader"),
                      ("all_acct_ratio", "long-short-account-ratio-contract")):
        try:
            d = okx(f"/api/v5/rubik/stat/contracts/{path}?instId={inst}&period=1H")
            res[key] = float(d[0][1])
            res[key + "_24h_ago"] = float(d[min(24, len(d) - 1)][1])
        except Exception as e:  # endpoint missing or rate limited
            res[key] = None
    return res


def coinbase_premium():
    cb = float(_http("https://api.exchange.coinbase.com/products/BTC-USD/ticker")["price"])
    ok = float(okx("/api/v5/market/ticker?instId=BTC-USDT")[0]["last"])
    # 24h average from hourly closes
    cbc = _http("https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=3600")[:24]
    okc = okx("/api/v5/market/candles?instId=BTC-USDT&bar=1H&limit=24")
    cbm = {int(r[0]): float(r[4]) for r in cbc}
    prem = [(cbm[int(r[0]) // 1000] / float(r[4]) - 1) * 100 for r in okc if int(r[0]) // 1000 in cbm]
    return {"now_pct": round((cb / ok - 1) * 100, 3), "avg24_pct": round(sum(prem) / len(prem), 3) if prem else None,
            "coinbase": cb, "okx": ok}


def taker_flow(coin):
    res = {}
    for kind in ("SPOT", "CONTRACTS"):
        d = okx(f"/api/v5/rubik/stat/taker-volume?ccy={coin}&instType={kind}&period=1H")
        # rows: [ts, sellVol, buyVol] newest first
        def net(n):
            rows = d[:n]
            b = sum(float(r[2]) for r in rows); s = sum(float(r[1]) for r in rows)
            return round((b - s) / (b + s) * 100, 1) if b + s else 0.0
        res[kind.lower()] = {"net4h_pct": net(4), "net24h_pct": net(24)}
    return res


def read(s):
    """Plain-language lines for the page and Telegram."""
    lines = []
    h = (s.get("hyperliquid") or {}).get("by_coin", {})
    for c in ("BTC", "ETH"):
        x = h.get(c)
        if x and (x["long_usd"] + x["short_usd"]) > 0:
            side = "net LONG" if x["net_long_pct"] > 10 else "net SHORT" if x["net_long_pct"] < -10 else "balanced"
            ent = x["avg_long_entry"] if x["net_long_pct"] >= 0 else x["avg_short_entry"]
            lines.append(f"Top HL traders {c}: {side} ({x['net_long_pct']:+.0f}%), "
                         f"{x['n_long']}L/{x['n_short']}S, avg entry {ent}")
            if x.get("fresh_net_pct") is not None:
                lines.append(f"  fresh (entered near now): {x['fresh_n_long']}L/{x['fresh_n_short']}S, net {x['fresh_net_pct']:+.0f}%")
    t = (s.get("okx_top") or {}).get("BTC", {})
    if t.get("top_pos_ratio") and t.get("all_acct_ratio"):
        lines.append(f"OKX BTC: top traders L/S {t['top_pos_ratio']:.2f} vs everyone {t['all_acct_ratio']:.2f}")
    cp = s.get("coinbase_premium") or {}
    if cp.get("now_pct") is not None:
        lines.append(f"Coinbase premium {cp['now_pct']:+.3f}% (24h avg {cp.get('avg24_pct')})")
    f = (s.get("taker") or {}).get("BTC", {})
    if f:
        lines.append(f"BTC taker flow 24h: spot {f['spot']['net24h_pct']:+.1f}%, perps {f['contracts']['net24h_pct']:+.1f}%")
    return lines


def update():
    OUT.mkdir(parents=True, exist_ok=True)
    s = {"made": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M+00:00")}
    for key, fn in (("hyperliquid", hyperliquid),
                    ("okx_top", lambda: {c: okx_top(c) for c in ("BTC", "ETH")}),
                    ("coinbase_premium", coinbase_premium),
                    ("taker", lambda: {c: taker_flow(c) for c in ("BTC", "ETH")})):
        try:
            s[key] = fn()
        except Exception as e:
            s[key] = None
            s.setdefault("errors", {})[key] = str(e)[:200]
    s["read"] = read(s)
    (OUT / "smart.json").write_text(json.dumps(s, indent=1))
    log = OUT / "smart_log.csv"
    hl = (s.get("hyperliquid") or {}).get("by_coin", {})
    ot = (s.get("okx_top") or {})
    tk = (s.get("taker") or {})
    row = {"ts": s["made"],
           "hl_btc_net": hl.get("BTC", {}).get("net_long_pct"), "hl_eth_net": hl.get("ETH", {}).get("net_long_pct"),
           "hl_btc_long_entry": hl.get("BTC", {}).get("avg_long_entry"),
           "hl_btc_fresh_net": hl.get("BTC", {}).get("fresh_net_pct"), "hl_eth_fresh_net": hl.get("ETH", {}).get("fresh_net_pct"),
           "okx_btc_top_pos": ot.get("BTC", {}).get("top_pos_ratio"), "okx_btc_all": ot.get("BTC", {}).get("all_acct_ratio"),
           "cb_prem": (s.get("coinbase_premium") or {}).get("now_pct"),
           "btc_spot_flow24": tk.get("BTC", {}).get("spot", {}).get("net24h_pct"),
           "btc_perp_flow24": tk.get("BTC", {}).get("contracts", {}).get("net24h_pct")}
    new = not log.exists()
    with log.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    for l in s["read"]:
        print(l)
    if s.get("errors"):
        print("errors:", s["errors"])
    return s


if __name__ == "__main__":
    update()

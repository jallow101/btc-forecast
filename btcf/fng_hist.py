"""Full Crypto Fear & Greed history (alternative.me) -> data/fng.csv"""
import csv, json, urllib.request
def main():
    req = urllib.request.Request("https://api.alternative.me/fng/?limit=0&format=json", headers={"User-Agent": "btc-forecast/1.0"})
    js = json.load(urllib.request.urlopen(req, timeout=30))
    rows = sorted((int(r["timestamp"]), int(r["value"]), r["value_classification"]) for r in js["data"])
    with open("data/fng.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["ts", "value", "label"]); w.writerows(rows)
    print(len(rows), rows[-1])
if __name__ == "__main__":
    main()

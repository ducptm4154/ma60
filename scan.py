"""Quét coin MEXC Futures bật lên từ SMA60.  python scan.py full | alert"""
import os, sys, time, html, json
import numpy as np, pandas as pd, requests

# ---- Cấu hình (sửa ở đây) ----
MA, AHEAD, MIN_TOUCH = 60, 10, 5
ATR_MULT = 1.2        # bật lên = tăng từ đáy ít nhất ngần này ATR
BREAK = 0.04          # thủng MA quá 4% = thất bại
NEAR_MAX = 0.03       # vùng chạm phía trên MA: 0.5 ATR, tối đa 3%
MIN_RATE = 60         # tỷ lệ bật tối thiểu (%) để báo Telegram
CASES = ["ICNT_USDT", "NOT_USDT", "PEPE_USDT", "CFG_USDT"]

BASE = "https://contract.mexc.com/api/v1/contract"
NATIVE = {"M30": ("Min30", 1800), "H1": ("Min60", 3600), "H4": ("Hour4", 14400),
          "D1": ("Day1", 86400), "W1": ("Week1", 604800)}
RESAMPLE = {"H6": ("H1", "6h"), "H12": ("H4", "12h"), "D3": ("D1", "72h")}
HIGHER = {"M30": "H4", "H1": "H4", "H4": "D1", "H6": "D1", "H12": "D1", "D1": "W1", "D3": "W1"}
ATR_TFS = {"M30", "H1", "H4"}   # khung nhỏ xếp hạng theo ATR, khung lớn theo +10%
http = requests.Session()

def get(url, **params):
    for i in range(4):
        try:
            time.sleep(0.12)
            r = http.get(url, params=params, timeout=20)
            r.raise_for_status()
            return r.json()["data"]
        except Exception as e:
            err = e
            time.sleep(2 ** i)
    raise err

def klines(sym, tf, full=True):
    name, sec = NATIVE[tf]
    end, parts = int(time.time()), []
    while True:
        d = get(f"{BASE}/kline/{sym}", interval=name, start=end - sec * 1999, end=end)
        if not d or not d.get("time"):
            break
        parts.append(pd.DataFrame({k: d[k] for k in ("time", "open", "high", "low", "close")}))
        first = d["time"][0]
        if not full or len(d["time"]) < 1900 or first >= end:
            break
        end = first - 1
    if not parts:
        return None
    df = pd.concat(parts).drop_duplicates("time").sort_values("time")
    df = df[df.time + sec <= time.time()]          # bỏ nến chưa đóng
    df.index = pd.to_datetime(df.time, unit="s")
    return df[["open", "high", "low", "close"]].astype(float)

def frames(sym, tfs, full=True):
    need = set(tfs) | {HIGHER[t] for t in tfs if t in HIGHER}
    need_native = {RESAMPLE[t][0] if t in RESAMPLE else t for t in need}
    out = {t: klines(sym, t, full) for t in need_native}
    for t in need & set(RESAMPLE):
        src, rule = RESAMPLE[t]
        if out[src] is not None:
            r = out[src].resample(rule, origin="epoch").agg(
                {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
            out[t] = r[r.index + pd.Timedelta(rule) <= pd.Timestamp.now("UTC").tz_localize(None)]
    return out

def indicators(df):
    df = df.copy()
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["ma"] = df.close.rolling(MA).mean()
    df["atr"] = tr.rolling(14).mean()
    return df

def analyse(df, higher):
    d = indicators(df)
    ma_known, atr_known = d.ma.shift().values, d.atr.shift().values   # không nhìn trước
    hi, lo, cl = d.high.values, d.low.values, d.close.values
    up = None
    if higher is not None:
        h = indicators(higher)
        flag = (h.close > h.ma).astype(float)
        flag.index = flag.index + (higher.index.to_series().diff().median())  # lúc nến đóng
        up = flag.reindex(d.index, method="ffill").values
    events, i = [], MA + 5
    while i < len(d) - AHEAD:
        m, a = ma_known[i], atr_known[i]
        near = min(0.5 * a / m, NEAR_MAX)
        from_above = (cl[i-5:i] > ma_known[i-5:i]).all() and lo[i-1] > ma_known[i-1] * (1 + near)
        if not (from_above and lo[i] <= m * (1 + near)):
            i += 1
            continue
        bottom, ok_atr, ok_10, gain = lo[i], False, False, 0.0
        failed = lo[i] < m * (1 - BREAK)
        for j in range(i + 1, i + AHEAD + 1):
            if failed or lo[j] < ma_known[j] * (1 - BREAK):
                failed = True
                break
            g = hi[j] / bottom - 1
            gain = max(gain, g)
            ok_atr |= hi[j] - bottom >= ATR_MULT * a
            ok_10 |= g >= 0.10
            bottom = min(bottom, lo[j])
        events.append((d.index[i], ok_atr, ok_10, failed, gain * 100,
                       np.nan if up is None else up[i], m))
        i += AHEAD
    return events

def current(df):
    d = indicators(df)
    last = d.iloc[-1]
    near = min(0.5 * last.atr / last.ma, NEAR_MAX)
    dist = last.close / last.ma - 1
    soon = 0 < dist <= 2 * near and (d.close.tail(5) > d.ma.tail(5)).all()
    return last, dist * 100, soon

def stats(sym, tf, f):
    df = f.get(tf)
    if df is None or len(df) < MA + AHEAD + 6:
        return None
    ev = analyse(df, f.get(HIGHER.get(tf)))
    if not ev or (len(ev) < MIN_TOUCH and sym not in CASES):
        return None
    e = pd.DataFrame(ev, columns=["t", "atr", "p10", "fail", "gain", "up", "ma"])
    pct = lambda s: round(s.mean() * 100) if len(s) else None
    trend = e[e.up == 1]
    main = e.atr if tf in ATR_TFS else e.p10
    n, p = len(e), main.mean()
    # điểm tin cậy (cận dưới Wilson): ít mẫu thì điểm thấp
    score = (p + 1.92/n - 1.96 * np.sqrt(p*(1-p)/n + 0.96/n**2)) / (1 + 3.84/n)
    hist = HISTORY.setdefault(sym, {})
    hist[tf] = [[f"{x.t + pd.Timedelta('7h'):%d/%m/%Y %H:%M}", float(f"{x.ma:.6g}"), round(x.gain, 1),
                 "Thủng" if x.fail else "Bật" if (x.atr if tf in ATR_TFS else x.p10) else "Không đạt"]
                for x in e.itertuples()][::-1]
    return dict(coin=sym, khung=tf, so_lan_cham=n, ty_le_ATR=pct(e.atr), ty_le_10pct=pct(e.p10),
                ty_le_thung=pct(e.fail), tang_trung_vi=round(e.gain.median(), 1),
                lan_khi_trend_len=len(trend),
                ty_le_khi_trend_len=pct(trend.atr if tf in ATR_TFS else trend.p10),
                lan_dau=str(e.t.iloc[0].date()), lan_cuoi=str(e.t.iloc[-1].date()), diem=round(score * 100))

HISTORY = {}

def cap_ranks():
    """Hạng vốn hóa từ CoinGecko (top 2000). Trùng ký hiệu thì lấy đồng vốn hóa lớn hơn."""
    ranks = {}
    for page in range(1, 9):
        for attempt in range(3):
            try:
                time.sleep(15)     # API không khóa chỉ cho khoảng 5 lần/phút
                res = http.get("https://api.coingecko.com/api/v3/coins/markets", timeout=30,
                               params=dict(vs_currency="usd", order="market_cap_desc", per_page=250, page=page))
                res.raise_for_status()
                for c in res.json():
                    if c.get("market_cap_rank"):
                        ranks.setdefault(c["symbol"].upper(), c["market_cap_rank"])
                break
            except Exception as e:
                print("CoinGecko:", e)
                time.sleep(60)
    return ranks

def cap_info(sym, ranks):
    base = sym.split("_")[0]
    n = ranks.get(base) or ranks.get(base.removeprefix("1000000").removeprefix("10000").removeprefix("1000"))
    if not n:
        return None, "Không rõ"
    low = (n - 1) // 100 * 100 + 1
    return n, f"{low}-{low + 99}"

def full():
    syms = [c["symbol"] for c in get(f"{BASE}/detail")
            if c.get("quoteCoin") == "USDT" and c.get("state") == 0]
    rows, errors = [], 0
    for k, s in enumerate(syms):
        try:
            f = frames(s, list(NATIVE) + list(RESAMPLE))
            rows += filter(None, (stats(s, t, f) for t in list(NATIVE) + list(RESAMPLE)))
        except Exception as e:
            errors += 1
            print(s, e)
        if k % 50 == 0:
            print(f"{k}/{len(syms)}", flush=True)
    if not rows:
        sys.exit("Không lấy được dữ liệu. Xem lỗi phía trên.")
    r = pd.DataFrame(rows).sort_values("diem", ascending=False)
    ranks = cap_ranks()
    r["hang_vh"] = pd.array([cap_info(c, ranks)[0] for c in r.coin], dtype="Int64")
    r["nhom_vh"] = [cap_info(c, ranks)[1] for c in r.coin]
    os.makedirs("docs", exist_ok=True)
    r.to_csv("docs/stats.csv", index=False)
    good = r[r.so_lan_cham >= MIN_TOUCH]
    merged = good.groupby("coin").agg(so_khung=("khung", "size"), khung=("khung", ", ".join),
                                      diem_cao_nhat=("diem", "max"), tong_lan_cham=("so_lan_cham", "sum"))
    with pd.ExcelWriter("docs/ma60.xlsx", engine="openpyxl") as x:
        merged.sort_values("diem_cao_nhat", ascending=False).to_excel(x, sheet_name="Gop")
        for t in list(NATIVE) + list(RESAMPLE):
            good[good.khung == t].to_excel(x, sheet_name=t, index=False)
        r[r.coin.isin(CASES)].to_excel(x, sheet_name="Case_cua_ban", index=False)
        for ws in x.sheets.values():          # bật sẵn bộ lọc Excel
            ws.auto_filter.ref = ws.dimensions
            ws.freeze_panes = "B2"
    os.makedirs("docs/h", exist_ok=True)
    for sym, h in HISTORY.items():
        with open(f"docs/h/{sym}.json", "w", encoding="utf-8") as out:
            json.dump(h, out, ensure_ascii=False)
    r.to_json("docs/data.json", orient="records")
    info = f"Cập nhật {pd.Timestamp.now('UTC'):%d/%m/%Y %H:%M} UTC, {len(syms)} coin, {errors} lỗi."
    with open("docs/index.html", "w", encoding="utf-8") as out:
        out.write(PAGE.replace("__INFO__", info))

PAGE = r"""<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MA60</title><style>
body{font:14px sans-serif;margin:8px}.w{overflow:auto;max-height:75vh}table{border-collapse:collapse}
td,th{border:1px solid #ccc;padding:4px 6px;white-space:nowrap}thead{position:sticky;top:0;background:#eef}
th{cursor:pointer}input{width:70px}button{padding:8px;margin:4px 0}td:first-child{color:#06c}</style>
<h3>Coin bật ở MA60</h3><p>__INFO__ <a href="ma60.xlsx">Tải Excel</a></p>
<h4 id="pt">Đề xuất lúc này</h4><div id="picks" class="w">Chưa có dữ liệu.</div><h4>Tất cả coin</h4>
<p>Ô lọc: cột số gõ 70 hoặc &gt;=70, &lt;30. Cột khung gõ H4 hoặc H4,H12. Nhóm vốn hóa gõ 101-200 hoặc 101-200,201-300 (dữ liệu CoinGecko). Bấm tiêu đề để sắp xếp, bấm tên coin để xem từng lần chạm.</p>
<button id="clr">Xóa bộ lọc</button> <span id="n"></span><div id="hist" class="w"></div>
<div class="w"><table><thead></thead><tbody></tbody></table></div>
<script>
const C={coin:"Coin",khung:"Khung",hang_vh:"Hạng vốn hóa",nhom_vh:"Nhóm vốn hóa",so_lan_cham:"Số lần chạm",ty_le_ATR:"Bật 1,2 ATR %",ty_le_10pct:"Bật 10% %",ty_le_thung:"Thủng %",tang_trung_vi:"Tăng trung vị %",lan_khi_trend_len:"Lần khi trend lên",ty_le_khi_trend_len:"Bật khi trend lên %",lan_dau:"Lần đầu",lan_cuoi:"Lần cuối",diem:"Điểm"};
const K=Object.keys(C),$=q=>document.querySelector(q);
let rows=[],F={},S=["diem",-1];
try{F=JSON.parse(localStorage.ma60||"{}")}catch(e){}
function ok(v,q,k){
 q=q.trim().toUpperCase();if(!q)return true;
 if(k=="khung"||k=="nhom_vh")return q.split(",").map(x=>x.trim()).includes(v);
 if(k=="coin"||k.startsWith("lan_d")||k=="lan_cuoi")return String(v).toUpperCase().includes(q);
 const m=q.match(/^(>=|<=|>|<|=)?\s*(-?[\d.]+)$/);if(!m)return true;
 if(v==null)return false;
 const n=+m[2],o=m[1]||">=";
 return o==">="?v>=n:o=="<="?v<=n:o==">"?v>n:o=="<"?v<n:v==n}
function draw(){
 const r=rows.filter(x=>K.every(k=>ok(x[k],F[k]||"",k)));
 const [k,d]=S;r.sort((a,b)=>(a[k]>b[k]?1:a[k]<b[k]?-1:0)*d);
 $("tbody").innerHTML=r.slice(0,300).map(x=>"<tr>"+K.map(k=>"<td>"+(x[k]??"")+"</td>").join("")+"</tr>").join("");
 $("#n").textContent=r.length+" dòng"+(r.length>300?" (hiện 300, hãy lọc thêm)":"")}
function head(){
 $("thead").innerHTML="<tr>"+K.map(k=>`<th data-k="${k}">${C[k]}</th>`).join("")+"</tr><tr>"+K.map(k=>`<td><input data-k="${k}" aria-label="Lọc ${C[k]}"></td>`).join("")+"</tr>";
 document.querySelectorAll("input").forEach(i=>{i.value=F[i.dataset.k]||"";i.oninput=()=>{F[i.dataset.k]=i.value;try{localStorage.ma60=JSON.stringify(F)}catch(e){}draw()}});
 document.querySelectorAll("th").forEach(h=>h.onclick=()=>{S=[h.dataset.k,S[0]==h.dataset.k?-S[1]:-1];draw()})}
$("#clr").onclick=()=>{F={};try{localStorage.removeItem("ma60")}catch(e){}head();draw()};
$("tbody").onclick=async e=>{
 const td=e.target.closest("td");if(!td||td.cellIndex)return;
 const c=td.textContent,t=td.nextSibling.textContent,h=await(await fetch("h/"+encodeURIComponent(c)+".json")).json();
 $("#hist").innerHTML=`<h4>${c} ${t} (giờ VN, mở nến)</h4><table><tr><th>Thời gian<th>MA60<th>Tăng từ đáy %<th>Kết quả</tr>`+h[t].map(x=>"<tr><td>"+x.join("<td>")).join("")+"</table>";
 $("#hist").scrollIntoView()};
fetch("picks.json",{cache:"no-store"}).then(r=>r.json()).then(p=>{
 $("#pt").textContent="Đề xuất lúc "+p.luc+" (giờ VN)";
 $("#picks").innerHTML=p.ds.length?"<table><tr><th>"+"Hạng,Coin,Khung,Cách MA %,Bật %,Số lần,Thủng %,Vào,SL,TP1,TP2,Điểm,Top vốn hóa".split(",").join("<th>")+"</tr>"+p.ds.map(x=>"<tr><td>"+x.join("<td>")).join("")+"</table>":"Hiện chưa coin nào đạt điều kiện."}).catch(()=>{});
head();fetch("data.json").then(r=>r.json()).then(d=>{rows=d;draw()});
</script>"""

def send(text):
    requests.post(f"https://api.telegram.org/bot{os.environ['TG_TOKEN']}/sendMessage",
                  data={"chat_id": os.environ["TG_CHAT"], "text": text, "parse_mode": "HTML"},
                  timeout=20).raise_for_status()

def alert():
    r = pd.read_csv("docs/stats.csv")
    main = np.where(r.khung.isin(ATR_TFS), r.ty_le_ATR, r.ty_le_10pct)
    r = r[(r.so_lan_cham >= MIN_TOUCH) & (main >= MIN_RATE)]
    sent_file = "docs/sent.csv"
    sent = pd.read_csv(sent_file) if os.path.exists(sent_file) else pd.DataFrame(columns=["key", "ts"])
    sent = sent[sent.ts > time.time() - 86400]      # mỗi coin-khung báo tối đa 1 lần/ngày
    keys, msgs, picks = set(sent.key), [], []
    for sym, group in r.groupby("coin"):
        try:
            f = frames(sym, list(group.khung), full=False)
            for _, s in group.iterrows():
                key = f"{sym}-{s.khung}"
                if f.get(s.khung) is None:
                    continue
                last, dist, soon = current(f[s.khung])
                h = f.get(HIGHER.get(s.khung))
                if h is not None:
                    hl = indicators(h).iloc[-1]
                    soon = soon and hl.close > hl.ma     # lọc xu hướng khung lớn
                if soon:
                    m = last.ma
                    rate = s.ty_le_ATR if s.khung in ATR_TFS else s.ty_le_10pct
                    grade = "A" if s.so_lan_cham >= 8 and rate >= 70 and s.ty_le_thung <= 30 else "B"
                    plan = [float(f"{v:.6g}") for v in (m, m*(1-BREAK), m+ATR_MULT*last.atr, m*1.1)]
                    picks.append([grade, sym, s.khung, round(dist, 1), int(rate), int(s.so_lan_cham),
                                  int(s.ty_le_thung), *plan, int(s.diem), s.nhom_vh])
                    if key not in keys:
                        msgs.append((grade == "A", s.diem, key,
                                     f"<b>Hạng {grade}: {html.escape(sym)} {s.khung}</b> còn {dist:.1f}% tới MA60\nTop vốn hóa: {s.nhom_vh}\n"
                                     f"Bật {rate:.0f}% / {s.so_lan_cham} lần, thủng {s.ty_le_thung:.0f}%\n"
                                     "Vào {} | SL {} | TP1 {} | TP2 {}".format(*plan)))
        except Exception as e:
            print(sym, e)
    picks.sort(key=lambda p: (p[0], -p[-2]))
    with open("docs/picks.json", "w", encoding="utf-8") as out:
        json.dump({"luc": f"{pd.Timestamp.now('UTC') + pd.Timedelta('7h'):%d/%m %H:%M}", "ds": picks[:10]}, out)
    top = sorted(msgs, reverse=True)[:10]
    for *_, text in top:
        send(text)
    new = pd.DataFrame([(k, time.time()) for _, _, k, _ in top], columns=["key", "ts"])
    pd.concat([sent, new]).to_csv(sent_file, index=False)

if __name__ == "__main__":
    full() if sys.argv[1:] == ["full"] else alert()

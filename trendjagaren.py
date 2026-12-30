"""Trendjägaren: swing- och daytradingsignaler för svenska aktier med köpnivå, SL och TP.
Data: Yahoo Finance (inofficiellt). Inte finansiell rådgivning."""
import json, math, random, urllib.parse, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

TZ = ZoneInfo("Europe/Stockholm")
AKTIER = """VOLV-B ERIC-B INVE-B ATCO-A SEB-A SWED-A SHB-A HM-B ASSA-B SAND HEXA-B
ESSITY-B TELIA EVO ABB AZN SAAB-B BOL NIBE-B ALFA EQT SKF-B SCA-B SSAB-B TEL2-B
ELUX-B SINCH SBB-B KINV-B LUND-B NDA-SE ADDT-B INDT TREL-B GETI-B AXFO""".split()


# ---------- Data ----------
def tolka(svar, lage):
    """Gör om Yahoos svar till en tabell med o, h, l, c, v."""
    r = svar["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    index = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(TZ)
    df = pd.DataFrame({k: q[n] for k, n in zip("ohlcv", ["open", "high", "low", "close", "volume"])},
                      index=index, dtype=float)
    if lage == "Swing":
        adj = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")
        if adj:  # justera historiken för utdelningar
            faktor = (pd.Series(adj, index=index, dtype=float) / df["c"]).fillna(1)
            for k in "ohlc":
                df[k] *= faktor
    else:  # behåll bara riktiga 5-minutersstaplar
        df = df[(df.index.minute % 5 == 0) & (df.index.second == 0)]
        df = df[(df.index.time >= time(9, 0)) & (df.index.time < time(17, 30))]
    df["v"] = df["v"].fillna(0)
    df = df.dropna()
    return df[~df.index.duplicated(keep="last")]


def hamta(namn, lage, period=None):
    standard, intervall = ("2y", "1d") if lage == "Swing" else ("1mo", "5m")
    period = period or standard
    url = ("https://query1.finance.yahoo.com/v8/finance/chart/"
           f"{urllib.parse.quote(namn if namn.startswith('^') else namn + '.ST')}?range={period}&interval={intervall}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as svar:
        return tolka(json.load(svar), lage)


def demodata(namn, lage, nu=None, antal=500):
    nu = nu or datetime.now(TZ)
    rnd = random.Random(zlib.crc32((namn + lage).encode()))
    if lage == "Swing":
        tider = pd.bdate_range(end=nu.date(), periods=antal, tz=TZ)
        steg = 0.017
    else:
        tider = pd.DatetimeIndex([t for d in pd.bdate_range(end=nu.date(), periods=20, tz=TZ)
                                  for t in pd.date_range(d + timedelta(hours=9), periods=102, freq="5min")
                                  if t <= nu])
        steg = 0.0025
    pris, rader = rnd.uniform(40, 400), []
    for _ in tider:
        o = pris * math.exp(rnd.gauss(0, steg / 4))
        c = o * math.exp(rnd.gauss(steg / 25, steg))
        rader.append((o, max(o, c) * (1 + rnd.random() * steg / 2),
                      min(o, c) * (1 - rnd.random() * steg / 2), c, rnd.lognormvariate(11, 0.6)))
        pris = c
    return pd.DataFrame(rader, columns=list("ohlcv"), index=tider)


# ---------- Signaler (samma regler live och i backtest) ----------
def indikatorer(df, lage):
    d = df.copy()
    for n in (9, 20):
        d[f"ema{n}"] = d["c"].ewm(span=n, adjust=False).mean()
    d["sma50"], d["sma200"] = d["c"].rolling(50).mean(), d["c"].rolling(200).mean()
    forra = d["c"].shift()
    tr = pd.concat([d["h"] - d["l"], (d["h"] - forra).abs(), (d["l"] - forra).abs()], axis=1).max(axis=1)
    d["atr"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    diff = d["c"].diff()
    upp = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    ner = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["rsi"] = (100 * upp / (upp + ner)).fillna(50)
    d["vsnitt"] = d["v"].shift().rolling(20).mean()

    if lage == "Swing":
        d["trend"] = (d["c"] > d["sma50"]) & (d["sma50"] > d["sma200"])
        utbrott = d["trend"] & (d["c"] > d["h"].shift().rolling(20).max()) \
            & (d["v"] > 1.3 * d["vsnitt"]) & (d["rsi"] < 78)
        rekyl = d["trend"] & (d["l"].rolling(3).min() <= d["ema20"]) & (d["c"] > d["ema20"]) \
            & (d["c"] > d["h"].shift()) & d["rsi"].between(40, 70)
    else:
        dag = d.index.date
        typ = (d["h"] + d["l"] + d["c"]) / 3
        d["vwap"] = (typ * d["v"]).groupby(dag).cumsum() / d["v"].groupby(dag).cumsum().replace(0, np.nan)
        start = d.index.time < time(9, 30)
        d["orh"] = d["h"].where(start).groupby(dag).transform("max")  # högsta 09:00-09:30
        tid = (d.index.time >= time(9, 30)) & (d.index.time < time(16, 30))
        d["trend"] = (d["c"] > d["vwap"]) & (d["ema9"] > d["ema20"])
        ok = d["trend"] & tid & (d["rsi"] < 80)
        utbrott = ok & (d["c"] > d["orh"]) & (d["c"].shift() <= d["orh"]) & (d["v"] > 1.5 * d["vsnitt"])
        rekyl = ok & (d["l"] <= d["ema20"]) & (d["c"] > d["o"]) & (d["c"] > d["h"].shift())
    d["utbrott"], d["rekyl"] = utbrott, rekyl & ~utbrott
    d["golv"] = d["l"].rolling(5 if lage == "Swing" else 6).min()
    return d


def nivaer(kop, atr, golv, lage):
    """SL under senaste botten, begränsad till 1-2,5 ATR. TP1 = 1R, TP2 = 2R."""
    risk = min(max(kop - (golv - 0.2 * atr), atr), 2.5 * atr)
    if lage == "Daytrading":
        risk = max(risk, 0.004 * kop)  # tätare stopp äts upp av kostnader
    return {"SL": kop - risk, "TP1": kop + risk, "TP2": kop + 2 * risk}


def borsen_oppen(nu):
    return nu.weekday() < 5 and time(9, 0) <= nu.time() < time(17, 30)


def analysera(namn, df, lage, nu):
    if lage == "Daytrading":  # bara färdiga staplar
        df = df[df.index + pd.Timedelta(minutes=5) <= nu]
    if len(df) < (200 if lage == "Swing" else 60):
        return None
    d = indikatorer(df, lage)
    s = d.iloc[-1]
    if not s["atr"] > 0:
        return None
    signal = "Utbrott" if s["utbrott"] else "Rekyl" if s["rekyl"] else ""
    farsk = True
    if lage == "Daytrading":
        alder = (nu - d.index[-1]).total_seconds() / 60 - 5
        farsk = borsen_oppen(nu) and d.index[-1].date() == nu.date() and alder <= 15 and nu.time() < time(16, 30)
    else:
        farsk = (nu.date() - d.index[-1].date()).days <= 5
    status = "KÖP" if signal and farsk else "BEVAKA" if s["trend"] and farsk else "AVVAKTA"
    styrka = 50 + 20 * bool(s["trend"]) + (s["rsi"] - 50) / 2 \
        + 10 * min(s["v"] / s["vsnitt"] if s["vsnitt"] > 0 else 0, 2)
    return {"Aktie": namn, "Status": status, "Typ": signal if status == "KÖP" else "",
            "Kurs": float(s["c"]), "Styrka": round(float(min(max(styrka, 0), 100))),
            **nivaer(float(s["c"]), float(s["atr"]), float(s["golv"]), lage),
            "RSI": round(float(s["rsi"])), "Senast": d.index[-1], "data": d}


def antal_aktier(kapital, riskprocent, kop, sl):
    if kop <= sl or kop <= 0:
        return 0
    return int(min(kapital * riskprocent / 100 / (kop - sl), kapital / kop))


def omsattning(d):
    """Typisk omsättning per handelsdag i kronor."""
    per_dag = (d["c"] * d["v"]).groupby(d.index.date).sum()
    return float(per_dag.tail(21).iloc[:-1].median()) if len(per_dag) > 1 else 0.0


@st.cache_data(ttl=900, show_spinner=False)
def marknadslage():
    try:
        c = hamta("^OMX", "Swing")["c"]
        return bool(c.iloc[-1] > c.tail(200).mean())
    except Exception:
        return None


# ---------- Backtest ----------
def backtest(d, lage, kostnad=0.001):
    """Köp på nästa stapels öppning. Halva säljs vid TP1, SL flyttas till köpkursen,
    resten säljs vid TP2. Nås både SL och TP i samma stapel räknas SL."""
    o, h, l, c = (d[k].to_numpy() for k in "ohlc")
    atr, golv = d["atr"].to_numpy(), d["golv"].to_numpy()
    sig = (d["utbrott"] | d["rekyl"]).to_numpy()
    dag, klock = d.index.date, d.index.time
    affarer, i, n = [], 0, len(d)
    while i < n - 1:
        j = i + 1
        if not (sig[i] and atr[i] > 0 and not math.isnan(golv[i])) or \
                (lage == "Daytrading" and (dag[j] != dag[i] or klock[j] >= time(16, 30))):
            i += 1
            continue
        kop = o[j]
        niv = nivaer(kop, atr[i], golv[i], lage)
        risk, sl = kop - niv["SL"], niv["SL"]
        kvar, vinst, start, klar = 1.0, 0.0, j, False
        while j < n:
            if o[j] <= sl or l[j] <= sl:
                vinst += kvar * (min(o[j], sl) - kop)
                klar = True
            else:
                if kvar == 1.0 and h[j] >= niv["TP1"]:
                    vinst += 0.5 * (max(o[j], niv["TP1"]) - kop)
                    kvar, sl = 0.5, kop
                if h[j] >= niv["TP2"]:
                    vinst += kvar * (max(o[j], niv["TP2"]) - kop)
                    klar = True
                elif (lage == "Swing" and j - start >= 20) or (lage == "Daytrading" and (
                        klock[j] >= time(17, 15) or (j + 1 < n and dag[j + 1] != dag[j]))):
                    vinst += kvar * (c[j] - kop)
                    klar = True
            if klar:
                affarer.append({"Datum": dag[start], "R": (vinst - 2 * kostnad * kop) / risk})
                break
            j += 1
        i = max(j, i + 1)
    return affarer


# ---------- Självlärande läge (swing, dagsstaplar) ----------
INDIKATORER = {
    "Utbrott": {"n": [10, 20, 50, 100]},
    "EMA-kors": {"snabb": [5, 9, 12, 20], "lang": [26, 50, 100]},
    "RSI-studs": {"niva": [30, 35, 40, 45, 50]},
    "MACD-kors": {"snabb": [8, 12], "lang": [21, 26, 35]},
    "Bollinger-studs": {"n": [10, 20, 30], "k": [1.5, 2.0, 2.5]},
    "Rekyl till EMA": {"n": [10, 20, 50]},
    "Momentum": {"n": [20, 60, 120], "gräns": [0.05, 0.10, 0.20]},
}
FILTER = ["inget", "över SMA50", "över SMA200", "SMA50 över SMA200", "hög volym"]
BEKRAFTELSE = ["ingen", "RSI över 50", "MACD över 0", "stänger starkt"]
MARKNAD = ["alltid", "OMXS30 över SMA200", "OMXS30 över SMA50"]
STYRKA = ["alla", "starkare än index"]
UTGANG = {"sl": [1.0, 1.5, 2.0, 2.5, 3.0], "tp": [1.0, 1.5, 2.0, 3.0, 4.0], "dagar": [5, 10, 20, 40, 60]}
STOPP = ["fast", "rörlig"]
VAL = {"filter": FILTER, "extra": BEKRAFTELSE, "marknad": MARKNAD, "styrka": STYRKA, "stopp": STOPP, **UTGANG}
START = {"ind": "Utbrott", "p": {"n": 20}, "filter": "SMA50 över SMA200", "sl": 1.5, "tp": 2.0, "dagar": 20,
         "extra": "ingen", "marknad": "alltid", "styrka": "alla", "stopp": "fast"}


class Serie:
    """En akties kurser med indikatorer som räknas en gång och återanvänds."""
    def __init__(self, df, index=None):
        self.df, self.cache = df, {}
        # marknadsläge och styrka mot index, dag för dag
        c = df["c"]
        self.styrka = (c / c.shift(126) - 1).fillna(0).to_numpy()
        self.marknad = {m: np.ones(len(df), bool) for m in MARKNAD}
        self.battre = np.ones(len(df), bool)
        if index is not None:
            ic = index["c"].set_axis(index.index.date)
            ic = ic[~ic.index.duplicated(keep="last")]
            def passa(serie):
                return serie.reindex(df.index.date, method="ffill").to_numpy()
            for n in (50, 200):
                self.marknad[f"OMXS30 över SMA{n}"] = passa(ic > ic.rolling(n).mean()).astype(bool)
            self.battre = self.styrka > np.nan_to_num(passa(ic / ic.shift(126) - 1).astype(float))
        self.o, self.h, self.l, self.c = (df[k].to_numpy() for k in "ohlc")
        self.datum = df.index.tz_localize(None).to_numpy().astype("datetime64[D]")
        forra = df["c"].shift()
        tr = pd.concat([df["h"] - df["l"], (df["h"] - forra).abs(), (df["l"] - forra).abs()], axis=1).max(axis=1)
        self.atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().to_numpy()

    def _ema(self, n):
        return self.df["c"].ewm(span=n, adjust=False, min_periods=n).mean()

    def signal(self, strategi):
        nyckel = (strategi["ind"], tuple(sorted(strategi["p"].items())),
                  *(strategi[k] for k in ("filter", "extra", "marknad", "styrka")))
        if nyckel in self.cache:
            return self.cache[nyckel]
        d, p, c = self.df, strategi["p"], self.df["c"]
        namn = strategi["ind"]

        def korsar(a, b):  # a går från under till över b
            return (a > b) & (a.shift() <= b.shift())

        if namn == "Utbrott":
            sig = c > d["h"].shift().rolling(p["n"]).max()
        elif namn == "EMA-kors":
            sig = korsar(self._ema(p["snabb"]), self._ema(p["lang"]))
        elif namn == "RSI-studs":
            diff = c.diff()
            upp = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
            ner = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
            rsi = 100 * upp / (upp + ner)
            sig = korsar(rsi, pd.Series(p["niva"], index=c.index))
        elif namn == "MACD-kors":
            macd = self._ema(p["snabb"]) - self._ema(p["lang"])
            sig = korsar(macd, macd.ewm(span=9, adjust=False).mean())
        elif namn == "Bollinger-studs":
            band = c.rolling(p["n"]).mean() - p["k"] * c.rolling(p["n"]).std()
            sig = korsar(c, band)
        elif namn == "Rekyl till EMA":
            ema = self._ema(p["n"])
            sig = (d["l"] <= ema) & (c > ema) & (c > d["h"].shift())
        else:  # Momentum
            avk = c / c.shift(p["n"]) - 1
            sig = korsar(avk, pd.Series(p["gräns"], index=c.index))

        f = strategi["filter"]
        if f == "över SMA50":
            sig &= c > c.rolling(50).mean()
        elif f == "över SMA200":
            sig &= c > c.rolling(200).mean()
        elif f == "SMA50 över SMA200":
            sig &= c.rolling(50).mean() > c.rolling(200).mean()
        elif f == "hög volym":
            sig &= d["v"] > 1.3 * d["v"].shift().rolling(20).mean()
        extra = strategi["extra"]
        if extra == "RSI över 50":
            diff = c.diff()
            sig &= diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean() \
                > (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        elif extra == "MACD över 0":
            sig &= self._ema(12) > self._ema(26)
        elif extra == "stänger starkt":
            sig &= c >= d["l"] + 0.7 * (d["h"] - d["l"])
        sig = sig.to_numpy(dtype=bool) & self.marknad[strategi["marknad"]]
        if strategi["styrka"] == "starkare än index":
            sig = sig & self.battre
        self.cache[nyckel] = sig
        return self.cache[nyckel]


def affarer_for(serie, strategi, fran, till, kostnad, signal=None, detalj=False):
    """R per affär med köp i [fran, till). Affären måste också avslutas före till."""
    sig = serie.signal(strategi) if signal is None else signal
    o, h, l, c, atr, datum = serie.o, serie.h, serie.l, serie.c, serie.atr, serie.datum
    ut, ledig, n = [], 0, len(c)
    for i in np.flatnonzero(sig):
        j = i + 1
        if i < ledig or j >= n or i < 200 or not atr[i] > 0 or datum[j] < fran or datum[j] >= till:
            continue
        kop = o[j]
        risk = strategi["sl"] * atr[i]
        sl, tp = kop - risk, kop + strategi["tp"] * risk
        sista, topp = j + strategi["dagar"], kop
        while j < n and datum[j] < till:
            if o[j] <= sl or l[j] <= sl:
                pris = min(o[j], sl)
            elif strategi.get("stopp") != "rörlig" and h[j] >= tp:
                pris = max(o[j], tp)
            elif j >= sista:
                pris = c[j]
            else:
                if strategi.get("stopp") == "rörlig":  # gäller från nästa dag
                    topp = max(topp, c[j])
                    sl = max(sl, topp - risk)
                j += 1
                continue
            r = (pris - kop - 2 * kostnad * kop) / risk
            ut.append((datum[i + 1], datum[j], r, risk / kop, serie.styrka[i]) if detalj else r)
            ledig = j
            break
        else:
            ledig = n
    return ut


def matt(serier, strategi, fran, till, kostnad):
    r = np.array([x for s in serier for x in affarer_for(s, strategi, fran, till, kostnad)])
    if len(r) < 30:
        return {"poäng": -99.0, "antal": len(r), "snitt": float(r.mean()) if len(r) else 0.0, "vinster": 0.0}
    # snitt i förhållande till spridningen: belönar jämna resultat på många affärer
    poang = r.mean() / (r.std() + 1e-9) * math.sqrt(min(len(r), 300))
    return {"poäng": float(poang), "antal": len(r), "snitt": float(r.mean()), "vinster": float((r > 0).mean())}


def robusthet(serier, strategi, kanter, kostnad):
    """Betyg över flera tidsperioder. Den sämsta perioden väger tungt."""
    a = [x for s in serier for x in affarer_for(s, strategi, kanter[0], kanter[-1], kostnad, detalj=True)]
    if not a:
        return -99.0
    datum, r = np.array([x[0] for x in a]), np.array([x[2] for x in a])
    poang = []
    for fran, till in zip(kanter[:-1], kanter[1:]):
        del_ = r[(datum >= fran) & (datum < till)]
        if len(del_) < 15:
            return -99.0
        poang.append(del_.mean() / (del_.std() + 1e-9) * math.sqrt(min(len(del_), 200)))
    return float(0.5 * min(poang) + 0.5 * np.mean(poang))


def slumpa(rnd):
    ind = rnd.choice(list(INDIKATORER))
    return {"ind": ind, "p": {k: rnd.choice(v) for k, v in INDIKATORER[ind].items()},
            **{k: rnd.choice(v) for k, v in VAL.items()}}


def mutera(strategi, rnd):
    ny = {**strategi, "p": dict(strategi["p"])}
    val = rnd.choice(["p", *VAL])
    if val == "p":
        k = rnd.choice(list(ny["p"]))
        ny["p"][k] = rnd.choice(INDIKATORER[ny["ind"]][k])
    else:
        ny[val] = rnd.choice(VAL[val])
    return ny


def korsa(a, b, rnd):
    """Barn med indikator från den ena och övriga val blandade från båda."""
    return {"ind": a["ind"], "p": dict(a["p"]), **{k: rnd.choice([a[k], b[k]]) for k in VAL}}


def giltig(s):
    try:
        regler = INDIKATORER[s["ind"]]
        return (set(s["p"]) == set(regler) and all(s["p"][k] in v for k, v in regler.items())
                and all(s[k] in v for k, v in VAL.items()))
    except (KeyError, TypeError):
        return False


def granser(serier, testandel=0.2):
    """Delar tiden: 60 % träning, 20 % kontroll, 20 % slutprov."""
    dagar = np.unique(np.concatenate([s.datum[200:] for s in serier]))
    n = len(dagar)
    return dagar[0], dagar[int(n * 0.6)], dagar[int(n * (1 - testandel))], dagar[-1] + 1


def trana(serier, mastare, rundor, kostnad, fro, framsteg=None):
    """Evolution: de bästa strategierna överlever, blandas och muteras."""
    rnd = random.Random(fro)
    t0, _, t2, _ = granser(serier)
    kanter = [t0, t0 + (t2 - t0) // 3, t0 + 2 * ((t2 - t0) // 3), t2]
    betyg = lambda x: robusthet(serier, x, kanter, kostnad)
    grupp = [(betyg(mastare), 0, mastare)]
    bast, byten = grupp[0][0], []
    for i in range(1, rundor + 1):
        if i <= rundor // 4 or len(grupp) < 2 or rnd.random() < 0.15:
            ny = slumpa(rnd)
        else:
            a, b = (max(rnd.sample(grupp, min(3, len(grupp))), key=lambda g: g[:2])[2] for _ in range(2))
            ny = mutera(korsa(a, b, rnd), rnd)
        if all(ny != g[2] for g in grupp):
            p = betyg(ny)
            grupp = sorted(grupp + [(p, i, ny)], key=lambda g: g[:2], reverse=True)[:30]
            if p > bast:
                mastare, bast = ny, p
                byten.append({"Försök": i, "Betyg": round(p, 2), "Strategi": beskriv(ny)})
        if framsteg and (i % 10 == 0 or i == rundor):
            framsteg(i / rundor, mastare)
    return mastare, byten


def slumpkop(serier, strategi, fran, till, kostnad, antal):
    """Jämförelse: samma SL, TP och tid men köp på slumpade dagar."""
    dagar = sum(int(((s.datum >= fran) & (s.datum < till)).sum()) for s in serier)
    andel = min(1.0, antal / max(dagar, 1) * 1.3)
    rng, snitt = np.random.default_rng(1), []
    for _ in range(10):
        r = [x for s in serier for x in affarer_for(
            s, strategi, fran, till, kostnad, signal=rng.random(len(s.c)) < andel)]
        if r:
            snitt.append(np.mean(r))
    return float(np.mean(snitt)) if snitt else 0.0


def portfolj(serier, strategi, fran, till, kostnad, riskp, max_pos=5):
    """Simulerar en portfölj (vinst bokas vid försäljning): högst max_pos innehav, vart och ett högst 1/max_pos av kapitalet."""
    affarer = sorted((a for s in serier for a in affarer_for(s, strategi, fran, till, kostnad, detalj=True)),
                     key=lambda a: (a[0], -a[4]))  # starkaste aktien först
    kapital, oppna = 1.0, []  # oppna: (säljdag, vinst i kapital)
    kurva = [(fran, 1.0)]
    for start, slut, r, riskandel, _ in affarer:
        for p in sorted(p for p in oppna if p[0] < start):
            kapital += p[1]
            kurva.append((p[0], kapital))
        oppna = [p for p in oppna if p[0] >= start]
        if len(oppna) >= max_pos:
            continue
        insats = kapital * min(riskp / 100 / riskandel, 1 / max_pos)
        oppna.append((slut, insats * riskandel * r))
    for slut, v in sorted(oppna):
        kapital += v
        kurva.append((slut, kapital))
    ar = max(int((till - fran).astype(int)), 1) / 365.25
    v = np.array([k for _, k in kurva])
    nedgang = float((v / np.maximum.accumulate(v) - 1).min())
    return max(kapital, 0.0) ** (1 / ar) - 1, nedgang, kurva


def arlig_avkastning(*args, **kwargs):
    return portfolj(*args, **kwargs)[0]


def kop_och_behall(serier, fran, till):
    """Årlig avkastning om alla aktier köpts lika mycket och bara behållits."""
    utfall = []
    for s in serier:
        i = np.flatnonzero((s.datum >= fran) & (s.datum < till))
        if len(i) > 1 and s.datum[i[0]] - fran < np.timedelta64(10, "D"):
            utfall.append(s.c[i[-1]] / s.c[i[0]])
    ar = max(int((till - fran).astype(int)), 1) / 365.25
    return float(np.mean(utfall)) ** (1 / ar) - 1 if utfall else 0.0


def beskriv(s):
    p = ", ".join(f"{k} {v}" for k, v in s["p"].items())
    utgang = f"rörlig stop {s['sl']} ATR" if s["stopp"] == "rörlig" else f"SL {s['sl']} ATR, TP {s['tp']}R"
    return (f"{s['ind']} ({p}), filter: {s['filter']}, bekräftelse: {s['extra']}, marknad: {s['marknad']}, "
            f"aktier: {s['styrka']}, {utgang}, max {s['dagar']} dagar")


@st.cache_data(ttl=3600, show_spinner="Hämtar 10 års historik...")
def ladda_historik(namnlista, demo):
    def en(namn):
        try:
            if demo:
                return namn, demodata(namn, "Swing", antal=2500)
            return namn, hamta(namn, "Swing", period="10y")
        except Exception:
            return namn, None
    with ThreadPoolExecutor(6) as pool:
        return {n: v for n, v in pool.map(en, [*namnlista, "^OMX"]) if v is not None and len(v) > 400}


def visa_larande(lista, demo, kapital, riskp, kostnad):
    st.write("Testar indikatorer mot gammal data och byter bara när en utmanare är bättre. "
             "Gäller swing: Yahoo ger för kort historik för att lära sig daytrading.")
    if demo:
        st.warning("DEMODATA: kurserna är slumpade, så det finns inget riktigt att lära sig.")
    data = ladda_historik(tuple(lista), demo)
    if not data:
        st.error("Kunde inte hämta historik. Prova igen om en stund eller slå på demodata.")
        return
    index = data.pop("^OMX", None)
    if index is None:
        st.warning("Kunde inte hämta OMXS30: marknadsfiltren är avstängda.")
    if not data:
        st.error("Kunde inte hämta historik för några aktier.")
        return
    serier = {n: Serie(df, index) for n, df in data.items()}
    alla = list(serier.values())

    fil = st.file_uploader("Ladda sparad strategi (valfritt)", type="json")
    if fil is not None and st.session_state.get("fil") != fil.name + str(fil.size):
        try:
            sparad = {**{k: START[k] for k in ("extra", "marknad", "styrka", "stopp")},
                      **json.loads(fil.getvalue())}
        except (ValueError, TypeError):
            sparad = None
        if giltig(sparad):
            st.session_state.update(mastare=sparad, byten=[], fil=fil.name + str(fil.size))
        else:
            st.error("Filen är inte en giltig strategi.")
    mastare = st.session_state.get("mastare", START)

    t0, t1, t2, t3 = granser(alla)
    ruta = st.empty()  # uppdateras medan träningen pågår

    def visa_avkastning(strategi):
        with ruta.container(border=True):
            st.write("**Årlig avkastning för nuvarande version**")
            a, b, c = st.columns(3)
            a.metric("Slutprov (ärligast)", f"{arlig_avkastning(alla, strategi, t2, t3, kostnad, riskp):+.1%}")
            b.metric("Träning och kontroll", f"{arlig_avkastning(alla, strategi, t0, t2, kostnad, riskp):+.1%}")
            c.metric("Köp och behåll, slutprov", f"{kop_och_behall(alla, t2, t3):+.1%}")
            st.caption(beskriv(strategi))

    visa_avkastning(mastare)
    rundor = st.select_slider("Antal försök", [300, 1000, 3000], value=1000)
    a, b = st.columns(2)
    if a.button("Träna vidare"):
        stapel = st.progress(0.0)
        gjorda = st.session_state.get("gjorda", 0)
        visad = [mastare]

        def framsteg(andel, nuvarande):
            stapel.progress(andel)
            if nuvarande != visad[0]:
                visad[0] = nuvarande
                visa_avkastning(nuvarande)

        mastare, nya = trana(alla, mastare, rundor, kostnad, gjorda + 1, framsteg)
        st.session_state.update(mastare=mastare, gjorda=gjorda + rundor,
                                byten=st.session_state.get("byten", []) + nya)
        st.info(f"{len(nya)} förbättringar på {rundor} försök." if nya else
                f"Inget bättre hittades på {rundor} försök.")
    if b.button("Börja om"):
        for k in ("mastare", "byten", "gjorda"):
            st.session_state.pop(k, None)
        mastare = START
    visa_avkastning(mastare)

    st.subheader("Bästa hittills")
    st.write(beskriv(mastare))
    st.caption(f"Försök hittills: {st.session_state.get('gjorda', 0)}")
    _, nedgang, kurva = portfolj(alla, mastare, t2, t3, kostnad, riskp)
    st.metric("Största nedgång i slutprovet (på sålda affärer)", f"{nedgang:.0%}")
    st.line_chart(pd.DataFrame({"Kapital (start 100)": [100 * k for _, k in kurva]},
                               index=pd.to_datetime([d for d, _ in kurva])))
    st.download_button("Spara strategin", json.dumps(mastare), "strategi.json", "application/json")

    resultat = {namn: matt(alla, mastare, fr, ti, kostnad)
                for namn, fr, ti in [("Träning", t0, t1), ("Kontroll", t1, t2), ("Slutprov", t2, t3)]}
    st.dataframe(pd.DataFrame([{"Period": n, "Affärer": m["antal"], "Snitt R": round(m["snitt"], 3),
                                "Andel vinster": f"{m['vinster']:.0%}"} for n, m in resultat.items()]),
                 hide_index=True, width="stretch")
    prov = resultat["Slutprov"]
    slump = slumpkop(alla, mastare, t2, t3, kostnad, prov["antal"])
    st.caption(f"Slutprovet ({t2} till {t3 - 1}) används aldrig för att välja strategi. "
               f"Slumpade köp med samma SL och TP gav {slump:+.3f} R.")
    if prov["antal"] < 30:
        st.warning("För få affärer i slutprovet för att säga något.")
    elif prov["snitt"] <= 0 or prov["snitt"] <= slump:
        st.error("Klarar inte slutprovet: förlorar pengar eller är inte bättre än slumpen. Handla inte på den.")
    else:
        st.success("Plus i slutprovet och bättre än slumpen. Det är lovande men ingen garanti.")
    if st.session_state.get("byten"):
        st.write("Byten av indikator:")
        st.dataframe(pd.DataFrame(st.session_state["byten"]), hide_index=True, width="stretch")

    st.subheader("Köpsignaler enligt strategin")
    idag = datetime.now(TZ).date()
    hittade = 0
    for namn, s in serier.items():
        if s.signal(mastare)[-1] and s.atr[-1] > 0 and (idag - s.df.index[-1].date()).days <= 5:
            kurs, risk = s.c[-1], mastare["sl"] * s.atr[-1]
            sl, tp = kurs - risk, kurs + mastare["tp"] * risk
            mal = "flytta upp SL när kursen stiger" if mastare["stopp"] == "rörlig" else f"TP {tp:.2f}"
            st.write(f"🟢 **{namn}** köp {kurs:.2f} · SL {sl:.2f} · {mal} · "
                     f"{antal_aktier(kapital, riskp, kurs, sl)} st")
            hittade += 1
    if not hittade:
        st.write("Inga köpsignaler på senaste handelsdagen.")


# ---------- App ----------
@st.cache_data(ttl=60, show_spinner="Hämtar kurser...")
def ladda(namnlista, lage, demo):
    def en(namn):
        try:
            return namn, (demodata if demo else hamta)(namn, lage), None
        except Exception as e:
            return namn, None, str(e)
    with ThreadPoolExecutor(6) as pool:
        svar = list(pool.map(en, namnlista))
    return ({n: v for n, v, _ in svar if v is not None and len(v)},
            {n: f for n, v, f in svar if f})


def graf(rad, lage):
    d = rad["data"].tail(90).copy()
    d["Tid"] = d.index.strftime("%y-%m-%d" if lage == "Swing" else "%d/%m %H:%M")
    d["upp"] = d["c"] >= d["o"]
    bas = alt.Chart(d[["Tid", "o", "h", "l", "c", "upp"]]).encode(
        x=alt.X("Tid:O", sort=None, title=None, axis=alt.Axis(labelOverlap=True)),
        color=alt.condition("datum.upp", alt.value("#2e9e5b"), alt.value("#d9534f")))
    veke = bas.mark_rule().encode(y=alt.Y("l:Q", scale=alt.Scale(zero=False), title="Kurs"), y2="h")
    kropp = bas.mark_bar().encode(y=alt.Y("o:Q", title="Kurs"), y2="c")
    linjer = pd.DataFrame({"Nivå": ["Köp", "SL", "TP1", "TP2"],
                           "Pris": [rad["Kurs"], rad["SL"], rad["TP1"], rad["TP2"]]})
    nivalinjer = alt.Chart(linjer).mark_rule(strokeDash=[6, 4], size=2).encode(
        y=alt.Y("Pris:Q", title="Kurs"), stroke=alt.Stroke("Nivå:N", scale=alt.Scale(
            domain=["Köp", "SL", "TP1", "TP2"], range=["#3b82f6", "#dc2626", "#86c98f", "#15803d"])))
    return (veke + kropp + nivalinjer).properties(height=380)


def visa(lista, lage, demo, kapital, riskp, kostnad):
    nu = datetime.now(TZ)
    data, fel = ladda(tuple(lista), lage, demo)
    rader = [r for r in (analysera(n, df, lage, nu) for n, df in data.items()) if r]
    tunna = {r["Aktie"] for r in rader if omsattning(r["data"]) < 10e6}
    for r in rader:
        if r["Aktie"] in tunna and r["Status"] == "KÖP":
            r["Status"], r["Typ"] = "BEVAKA", ""  # för svår att handla utan glidning
    if not demo:
        lage_index = marknadslage()
        if lage_index is False:
            st.error("Marknaden är svag (OMXS30 under 200-dagars snitt). Köpsignaler misslyckas oftare.")
        elif lage_index:
            st.success("Marknaden är stark (OMXS30 över 200-dagars snitt).")
    if tunna:
        st.caption("Inga köpsignaler för aktier med låg omsättning: " + ", ".join(sorted(tunna)))
    if demo:
        st.warning("DEMODATA: alla kurser är påhittade.")
    if fel:
        with st.expander(f"{len(fel)} aktier kunde inte hämtas"):
            st.write(fel)
    if not rader:
        st.error("Ingen data att visa just nu. Prova igen om en stund eller slå på demodata.")
        return
    senast = max(r["Senast"] for r in rader)
    if lage == "Daytrading" and not borsen_oppen(nu):
        st.info("Börsen är stängd. Inga daytradingsignaler förrän den öppnar (vardagar 09:00-17:30).")
    elif lage == "Daytrading" and nu.time() < time(9, 30):
        st.info("Daytradingsignaler visas från 09:30.")
    elif lage == "Swing" and borsen_oppen(nu):
        st.info("Börsen är öppen: swingsignaler är preliminära tills dagen stängt.")
    st.caption(f"Senaste stapel: {senast:%Y-%m-%d %H:%M}" if lage == "Daytrading"
               else f"Senaste handelsdag: {senast:%Y-%m-%d}")

    ordning = {"KÖP": 0, "BEVAKA": 1, "AVVAKTA": 2}
    rader.sort(key=lambda r: (ordning[r["Status"]], -r["Styrka"]))
    a, b, c = st.columns(3)
    a.metric("Köpsignaler", sum(r["Status"] == "KÖP" for r in rader), border=True)
    b.metric("Att bevaka", sum(r["Status"] == "BEVAKA" for r in rader), border=True)
    c.metric("Skannade", len(rader), border=True)

    signaler, detalj, test, hjalp = st.tabs(["Signaler", "Aktie", "Backtest", "Så funkar det"])
    with signaler:
        kop = [r for r in rader if r["Status"] == "KÖP"]
        if not kop:
            st.write("Inga köpsignaler just nu. Att avstå är också ett beslut.")
        for r in kop:
            with st.container(border=True):
                st.subheader(f"🟢 {r['Aktie']} · {r['Typ']}")
                k = st.columns(4)
                for kol, namn, varde in zip(k, ["Köp", "SL", "TP1", "TP2"],
                                            [r["Kurs"], r["SL"], r["TP1"], r["TP2"]]):
                    kol.metric(namn, f"{varde:.2f}")
                st.caption(f"Antal: {antal_aktier(kapital, riskp, r['Kurs'], r['SL'])} st")
        tabell = pd.DataFrame([{k: r[k] for k in ["Aktie", "Status", "Typ", "Kurs", "Styrka", "RSI"]}
                               for r in rader])
        st.dataframe(tabell.round(2), hide_index=True, width="stretch")

    with detalj:
        val = st.selectbox("Välj aktie", [r["Aktie"] for r in rader], key="val")
        r = next(x for x in rader if x["Aktie"] == val)
        if r["Status"] != "KÖP":
            st.warning(f"Status {r['Status']}: ingen köpsignal. Nivåerna visar bara hur en affär skulle se ut.")
        k = st.columns(4)
        for kol, namn in zip(k, ["Kurs", "SL", "TP1", "TP2"]):
            kol.metric(namn, f"{r[namn]:.2f}",
                       None if namn == "Kurs" else f"{(r[namn] / r['Kurs'] - 1) * 100:+.1f}%", delta_color="off")
        st.altair_chart(graf(r, lage), width="stretch")
        n = antal_aktier(kapital, riskp, r["Kurs"], r["SL"])
        st.write(f"**{n} aktier** för {n * r['Kurs']:,.0f} kr. Förlust vid SL cirka "
                 f"{n * (r['Kurs'] - r['SL']):,.0f} kr, plus courtage och glidning.")

    with test:
        nyckel = (lage, demo, kostnad, tuple(lista))
        if st.button("Kör backtest"):
            affarer = [a for x in rader for a in backtest(x["data"], lage, kostnad)]
            st.session_state["bt"] = (nyckel, affarer)
        sparad = st.session_state.get("bt")
        if sparad and sparad[0] == nyckel:
            t = pd.DataFrame(sparad[1])
            if t.empty:
                st.write("Inga avslutade affärer i perioden.")
            else:
                k = st.columns(3)
                k[0].metric("Affärer", len(t))
                k[1].metric("Andel vinster", f"{(t['R'] > 0).mean():.0%}")
                k[2].metric("Snitt per affär", f"{t['R'].mean():+.2f} R")
                st.line_chart(t.sort_values("Datum").reset_index(drop=True)["R"].cumsum())
                st.caption("Kurvan är summan av R. 1 R = det du riskerar i en affär. "
                           "Negativt snitt betyder att strategin har förlorat pengar.")
        st.caption("Swing testas på cirka 2 år, daytrading på cirka 1 månad (för kort för säkra slutsatser). "
                   "Affärer i olika aktier kan överlappa, och listan är dagens bolag.")

    with hjalp:
        st.markdown("""
**Swing** (dagsstaplar, håll dagar till veckor)
- Trend: kurs över 50-dagars snitt, som ligger över 200-dagars.
- Utbrott: ny 20-dagars topp med hög volym. Rekyl: studs från 20-dagars snitt.

**Daytrading** (5-minutersstaplar, sälj samma dag)
- Trend: kurs över VWAP (dagens volymvägda snittkurs) och kort snitt över långt.
- Utbrott över första halvtimmens högsta, eller studs från kort snitt. Köp 09:30-16:30.

**Plan:** lägg SL direkt. Sälj hälften vid TP1 och flytta SL till köpkursen. Sälj resten vid TP2.
Endast köp, ingen blankning. Rapporter och nyheter syns inte i signalerna.
""")


def main():
    st.set_page_config(page_title="Trendjägaren", page_icon="🎯", layout="wide")
    st.title("🎯 Trendjägaren")
    lage = st.radio("Läge", ["Swing", "Daytrading", "Självlärande"], horizontal=True)
    with st.sidebar:
        kapital = st.number_input("Kapital (kr)", 1000, 100_000_000, 20000, step=1000)
        riskp = st.slider("Risk per affär (%)", 0.25, 3.0, 1.0, 0.25)
        kostnad = st.slider("Kostnad per köp/sälj (%)", 0.0, 0.5, 0.1, 0.01) / 100
        extra = st.text_input("Lägg till aktier (t.ex. CAST, WIHL)")
        auto = st.toggle("Uppdatera varje minut")
        demo = st.toggle("Demodata (påhittad)")
    lista = list(dict.fromkeys(AKTIER + [x.strip().upper() for x in extra.split(",") if x.strip()]))
    if st.button("Uppdatera nu"):
        ladda.clear()
        ladda_historik.clear()
    if lage == "Självlärande":
        visa_larande(lista, demo, kapital, riskp, kostnad)
    else:
        st.fragment(run_every="60s" if auto else None)(visa)(lista, lage, demo, kapital, riskp, kostnad)
    st.caption("Regelbaserade signaler, inte finansiell rådgivning. Kontrollera alltid kursen hos din mäklare.")


if __name__ == "__main__":
    main()

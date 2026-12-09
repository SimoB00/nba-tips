import io
import os
import re
import json
import math
import urllib.request
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# -----------------------------
# CONFIGURAZIONE PAGINA
# -----------------------------
st.set_page_config(
    page_title="NBA Tip & Stats Analyzer",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Stile CSS identico ad app_5.py
st.markdown("""
<style>
    .metric-card {
        background-color: #1E2129;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #2E3340;
        text-align: center;
    }
    .tip-badge {
        background-color: #133929;
        color: #2CEAA3;
        padding: 8px 14px;
        border-radius: 8px;
        font-weight: bold;
        border: 1px solid #2CEAA3;
        display: inline-block;
        margin: 4px;
    }
    .player-badge {
        background-color: #271E38;
        color: #D8B4FE;
        padding: 8px 14px;
        border-radius: 8px;
        font-weight: bold;
        border: 1px solid #A855F7;
        display: inline-block;
        margin: 4px;
    }
    .bet-builder-box {
        background: linear-gradient(135deg, #182232 0%, #1E293B 100%);
        border: 1px solid #38BDF8;
        border-radius: 12px;
        padding: 16px 20px;
        margin-top: 8px;
        margin-bottom: 12px;
    }
    .bb-leg {
        background-color: #0F172A;
        color: #7DD3FC;
        padding: 7px 13px;
        border-radius: 8px;
        font-weight: 600;
        border: 1px solid #0284C7;
        display: inline-block;
        margin: 4px 6px 4px 0;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# NORMALIZZAZIONE NOMI SQUADRE NBA
# -----------------------------
TEAM_NAME_MAP = {
    "Atlanta Hawks": "Atlanta Hawks", "Hawks": "Atlanta Hawks",
    "Boston Celtics": "Boston Celtics", "Celtics": "Boston Celtics",
    "Brooklyn Nets": "Brooklyn Nets", "Nets": "Brooklyn Nets",
    "Charlotte Hornets": "Charlotte Hornets", "Hornets": "Charlotte Hornets",
    "Chicago Bulls": "Chicago Bulls", "Bulls": "Chicago Bulls",
    "Cleveland Cavaliers": "Cleveland Cavaliers", "Cavaliers": "Cleveland Cavaliers",
    "Dallas Mavericks": "Dallas Mavericks", "Mavericks": "Dallas Mavericks",
    "Denver Nuggets": "Denver Nuggets", "Nuggets": "Denver Nuggets",
    "Detroit Pistons": "Detroit Pistons", "Pistons": "Detroit Pistons",
    "Golden State Warriors": "Golden State Warriors", "Warriors": "Golden State Warriors",
    "Houston Rockets": "Houston Rockets", "Rockets": "Houston Rockets",
    "Indiana Pacers": "Indiana Pacers", "Pacers": "Indiana Pacers",
    "LA Clippers": "Los Angeles Clippers", "Los Angeles Clippers": "Los Angeles Clippers", "Clippers": "Los Angeles Clippers",
    "Los Angeles Lakers": "Los Angeles Lakers", "Lakers": "Los Angeles Lakers",
    "Memphis Grizzlies": "Memphis Grizzlies", "Grizzlies": "Memphis Grizzlies",
    "Miami Heat": "Miami Heat", "Heat": "Miami Heat",
    "Milwaukee Bucks": "Milwaukee Bucks", "Bucks": "Milwaukee Bucks",
    "Minnesota Timberwolves": "Minnesota Timberwolves", "Timberwolves": "Minnesota Timberwolves",
    "New Orleans Pelicans": "New Orleans Pelicans", "Pelicans": "New Orleans Pelicans",
    "New York Knicks": "New York Knicks", "Knicks": "New York Knicks",
    "Oklahoma City Thunder": "Oklahoma City Thunder", "Thunder": "Oklahoma City Thunder",
    "Orlando Magic": "Orlando Magic", "Magic": "Orlando Magic",
    "Philadelphia 76ers": "Philadelphia 76ers", "76ers": "Philadelphia 76ers",
    "Phoenix Suns": "Phoenix Suns", "Suns": "Phoenix Suns",
    "Portland Trail Blazers": "Portland Trail Blazers", "Trail Blazers": "Portland Trail Blazers",
    "Sacramento Kings": "Sacramento Kings", "Kings": "Sacramento Kings",
    "San Antonio Spurs": "San Antonio Spurs", "Spurs": "San Antonio Spurs",
    "Toronto Raptors": "Toronto Raptors", "Raptors": "Toronto Raptors",
    "Utah Jazz": "Utah Jazz", "Jazz": "Utah Jazz",
    "Washington Wizards": "Washington Wizards", "Wizards": "Washington Wizards",
}

SHORT_TO_FULL = {
    "Hawks": "Atlanta Hawks", "Celtics": "Boston Celtics", "Nets": "Brooklyn Nets",
    "Hornets": "Charlotte Hornets", "Bulls": "Chicago Bulls", "Cavaliers": "Cleveland Cavaliers",
    "Mavericks": "Dallas Mavericks", "Nuggets": "Denver Nuggets", "Pistons": "Detroit Pistons",
    "Warriors": "Golden State Warriors", "Rockets": "Houston Rockets", "Pacers": "Indiana Pacers",
    "Clippers": "Los Angeles Clippers", "Lakers": "Los Angeles Lakers", "Grizzlies": "Memphis Grizzlies",
    "Heat": "Miami Heat", "Bucks": "Milwaukee Bucks", "Timberwolves": "Minnesota Timberwolves",
    "Pelicans": "New Orleans Pelicans", "Knicks": "New York Knicks", "Thunder": "Oklahoma City Thunder",
    "Magic": "Orlando Magic", "76ers": "Philadelphia 76ers", "Suns": "Phoenix Suns",
    "Trail Blazers": "Portland Trail Blazers", "Kings": "Sacramento Kings", "Spurs": "San Antonio Spurs",
    "Raptors": "Toronto Raptors", "Jazz": "Utah Jazz", "Wizards": "Washington Wizards",
}


def normalizza_squadra_nba(nome):
    s = str(nome).strip()
    if s in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[s]
    for k, v in TEAM_NAME_MAP.items():
        if k.lower() == s.lower():
            return v
    return s


def calcola_stagione_nba_corrente():
    oggi = datetime.now()
    anno_inizio = oggi.year if oggi.month >= 8 else oggi.year - 1
    return f"{anno_inizio}-{anno_inizio + 1}"


# -----------------------------
# CARICAMENTO DATI LOCALI
# -----------------------------
@st.cache_data(ttl=3600, show_spinner=False)
def carica_dati_nba():
    g_candidates = ["nba_games.csv", "nba_games_snello.csv", "Games.csv"]
    g_path = next((p for p in g_candidates if os.path.exists(p)), None)
    if g_path is None:
        return pd.DataFrame(), pd.DataFrame()

    df_g = pd.read_csv(g_path, low_memory=False)
    df_g["Data_dt"] = pd.to_datetime(df_g["gameDate"], errors="coerce")
    df_g = df_g.dropna(subset=["Data_dt"]).copy()
    if "gameType" in df_g.columns:
        df_g = df_g[~df_g["gameType"].isin(["Preseason", "Pre Season", "All-Star Game"])].copy()

    df_g["Squadra_Casa"] = (df_g["hometeamCity"].fillna("") + " " + df_g["hometeamName"].fillna("")).str.strip().apply(normalizza_squadra_nba)
    df_g["Squadra_Trasferta"] = (df_g["awayteamCity"].fillna("") + " " + df_g["awayteamName"].fillna("")).str.strip().apply(normalizza_squadra_nba)
    df_g["Punti_Casa"] = pd.to_numeric(df_g["homeScore"], errors="coerce")
    df_g["Punti_Trasferta"] = pd.to_numeric(df_g["awayScore"], errors="coerce")
    df_g = df_g.dropna(subset=["Punti_Casa", "Punti_Trasferta"]).copy()
    df_g["Totale_Punti"] = df_g["Punti_Casa"] + df_g["Punti_Trasferta"]
    df_g["Diff_Punti"] = df_g["Punti_Casa"] - df_g["Punti_Trasferta"]
    df_g["Data"] = df_g["Data_dt"].dt.strftime("%d/%m/%Y")
    df_g["Stagione"] = np.where(
        df_g["Data_dt"].dt.month >= 8,
        df_g["Data_dt"].dt.year.astype(str) + "-" + (df_g["Data_dt"].dt.year + 1).astype(str),
        (df_g["Data_dt"].dt.year - 1).astype(str) + "-" + df_g["Data_dt"].dt.year.astype(str),
    )
    df_g = df_g.sort_values(["Data_dt", "gameId"]).reset_index(drop=True)

    p_candidates = ["nba_players.csv", "nba_players_snello.csv"]
    p_path = next((p for p in p_candidates if os.path.exists(p)), None)
    if p_path is None:
        return df_g, pd.DataFrame()

    df_p = pd.read_csv(p_path, low_memory=False)
    df_p["Data_dt"] = pd.to_datetime(df_p["gameDate"], errors="coerce")
    df_p = df_p.dropna(subset=["Data_dt"]).copy()
    df_p["numMinutes"] = pd.to_numeric(df_p["numMinutes"], errors="coerce").fillna(0)
    df_p = df_p[df_p["numMinutes"] > 0].copy()

    if "twoPointersMade" not in df_p.columns and {"fieldGoalsMade", "threePointersMade"}.issubset(df_p.columns):
        df_p["twoPointersMade"] = df_p["fieldGoalsMade"] - df_p["threePointersMade"]
    if "twoPointersAttempted" not in df_p.columns and {"fieldGoalsAttempted", "threePointersAttempted"}.issubset(df_p.columns):
        df_p["twoPointersAttempted"] = df_p["fieldGoalsAttempted"] - df_p["threePointersAttempted"]

    df_p["Team_Full"] = df_p["playerteamName"].astype(str).str.strip().map(SHORT_TO_FULL).fillna(df_p["playerteamName"].astype(str).str.strip().apply(normalizza_squadra_nba))
    df_p["Opp_Full"] = df_p["opponentteamName"].astype(str).str.strip().map(SHORT_TO_FULL).fillna(df_p["opponentteamName"].astype(str).str.strip().apply(normalizza_squadra_nba))
    df_p["PRA"] = df_p["points"] + df_p["reboundsTotal"] + df_p["assists"]
    df_p["Data"] = df_p["Data_dt"].dt.strftime("%d/%m/%Y")
    df_p = df_p.sort_values(["Data_dt", "gameId"]).reset_index(drop=True)

    return df_g, df_p


# -----------------------------
# FEED AUTOMATICO PARTITE NBA (ESPN)
# -----------------------------
def _estrai_eventi_nba_espn(data_json, includi_giocate=True):
    partite = []
    for ev in data_json.get("events", []):
        event_id = str(ev.get("id", "")).strip()
        status_state = ev.get("status", {}).get("type", {}).get("state", "")
        if status_state in ["pre", "in"] or (includi_giocate and status_state == "post"):
            dt_str = ev.get("date", "")
            try:
                dt_utc = datetime.fromisoformat(dt_str.replace("Z", "+00:00"))
                dt_it = dt_utc + timedelta(hours=1)
                data_fmt = dt_it.strftime("%d/%m/%Y")
                ora_fmt = dt_it.strftime("%H:%M")
            except Exception:
                dt_utc = datetime.now(timezone.utc)
                data_fmt, ora_fmt = dt_str[:10], ""

            comps = ev.get("competitions", [{}])[0].get("competitors", [])
            home_raw, away_raw = "", ""
            home_score, away_score = None, None
            for c in comps:
                if c.get("homeAway") == "home":
                    home_raw = c.get("team", {}).get("displayName", "")
                    if status_state in ["post", "in"]:
                        try:
                            home_score = int(str(c.get("score", "")).strip())
                        except Exception:
                            home_score = None
                elif c.get("homeAway") == "away":
                    away_raw = c.get("team", {}).get("displayName", "")
                    if status_state in ["post", "in"]:
                        try:
                            away_score = int(str(c.get("score", "")).strip())
                        except Exception:
                            away_score = None

            stato_label = "⏳ In programma"
            if status_state == "in":
                stato_label = f"🔴 Live ({home_score or 0}-{away_score or 0})"
            elif status_state == "post":
                stato_label = f"✅ Giocata ({home_score or 0}-{away_score or 0})"

            if home_raw and away_raw:
                partite.append({
                    "event_id": event_id,
                    "Data_dt": dt_utc,
                    "Data": data_fmt,
                    "Ora": ora_fmt,
                    "Casa": normalizza_squadra_nba(home_raw),
                    "Trasferta": normalizza_squadra_nba(away_raw),
                    "Stato": stato_label,
                    "Stato_raw": status_state,
                    "Punti_Casa_live": home_score,
                    "Punti_Trasferta_live": away_score,
                })
    return partite


@st.cache_data(ttl=1800, show_spinner=False)
def scarica_prossime_partite_nba(giorni_indietro=3, giorni_avanti=7):
    oggi = datetime.now(timezone.utc)
    partite_map = {}

    try:
        req = urllib.request.Request(
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            headers={"User-Agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for p in _estrai_eventi_nba_espn(data, includi_giocate=True):
            partite_map[(p["Data"], p["Casa"], p["Trasferta"])] = p
    except Exception:
        pass

    for offset in range(-giorni_indietro, giorni_avanti + 1):
        giorno_str = (oggi + timedelta(days=offset)).strftime("%Y%m%d")
        url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={giorno_str}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            for p in _estrai_eventi_nba_espn(data, includi_giocate=True):
                partite_map[(p["Data"], p["Casa"], p["Trasferta"])] = p
        except Exception:
            continue

    partite = list(partite_map.values())
    partite.sort(key=lambda x: x["Data_dt"])
    return partite


# -----------------------------
# FUNZIONI STATISTICHE & PROBABILITÀ
# -----------------------------
def norm_cdf(x, mu, sigma):
    if sigma <= 1e-6:
        return 1.0 if x >= mu else 0.0
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def media_pesata(valori, pesi):
    mask = ~np.isnan(valori) & ~np.isnan(pesi)
    if np.sum(pesi[mask]) == 0:
        return 0.0
    return float(np.sum(valori[mask] * pesi[mask]) / np.sum(pesi[mask]))


def _forma_ruolo_nba(df_sub, squadra, ruolo, ultimi_n=8):
    if ruolo == "casa":
        sub = df_sub[df_sub["Squadra_Casa"] == squadra].tail(ultimi_n)
        if sub.empty:
            return 50.0, 0
        wins = (sub["Punti_Casa"] > sub["Punti_Trasferta"]).astype(float).values
    else:
        sub = df_sub[df_sub["Squadra_Trasferta"] == squadra].tail(ultimi_n)
        if sub.empty:
            return 50.0, 0
        wins = (sub["Punti_Trasferta"] > sub["Punti_Casa"]).astype(float).values
    w = np.linspace(0.6, 1.0, len(wins))
    return float(np.sum(wins * w) / np.sum(w) * 100.0), int(len(wins))


def _costruisci_bet_builder_nba(sq_casa, sq_trasf, pt_c, pt_t, pt_tot, diff_att, p1, p2,
                               ou_dict, hcp_dict, min_prob_leg=70.0):
    candidati = [
        ("esito", f"1 ({sq_casa})", p1, "1"),
        ("esito", f"2 ({sq_trasf})", p2, "2"),
    ]
    for hcp, prob_h in hcp_dict.items():
        if hcp > 0:
            candidati.append(("handicap", f"1 ({sq_casa} +{hcp:.1f})", prob_h, f"hcp_c_{hcp}"))
            candidati.append(("handicap", f"2 ({sq_trasf} +{hcp:.1f})", hcp_dict.get(-hcp, 0.0), f"hcp_t_{hcp}"))

    for line, vals in ou_dict.items():
        candidati.append(("totale", f"Over {line:.1f} Punti", vals["Over"], f"ov_{line}"))
        candidati.append(("totale", f"Under {line:.1f} Punti", vals["Under"], f"un_{line}"))

    # Punti squadra casa / trasferta
    soglia_c = np.floor(pt_c - 6.0) + 0.5
    soglia_t = np.floor(pt_t - 6.0) + 0.5
    p_c_ov = (1.0 - norm_cdf(soglia_c, pt_c, 11.5)) * 100.0
    p_t_ov = (1.0 - norm_cdf(soglia_t, pt_t, 11.5)) * 100.0
    candidati.append(("punti_sq", f"{sq_casa} Over {soglia_c:.1f} Pt", p_c_ov, "c_ov_pt"))
    candidati.append(("punti_sq", f"{sq_trasf} Over {soglia_t:.1f} Pt", p_t_ov, "t_ov_pt"))

    candidati = [c for c in candidati if c[2] >= float(min_prob_leg)]
    candidati.sort(key=lambda x: x[2], reverse=True)

    scelte = []
    for cand in candidati:
        if not scelte:
            scelte.append(cand)
            continue
        prima = scelte[0]
        if cand[0] == prima[0]:
            continue
        # Evita combinazioni incompatibili tra esito e handicap
        if {prima[0], cand[0]} == {"esito", "handicap"}:
            continue
        scelte.append(cand)
        if len(scelte) == 2:
            break

    if len(scelte) == 2:
        p_comb = (scelte[0][2] / 100.0) * (scelte[1][2] / 100.0) * 100.0
    elif len(scelte) == 1:
        p_comb = scelte[0][2]
    else:
        p_comb = 0.0

    return {
        "legs": [{"mercato": s[0], "label": s[1], "prob": s[2]} for s in scelte],
        "prob_combinata": p_comb
    }


def analizza_match_nba(df_sub, sq_casa, sq_trasf, min_prob_bb=70.0):
    forma_c_pct, n_fc = _forma_ruolo_nba(df_sub, sq_casa, "casa", ultimi_n=8)
    forma_t_pct, n_ft = _forma_ruolo_nba(df_sub, sq_trasf, "trasferta", ultimi_n=8)
    fatt_c = 1.0 + (((forma_c_pct - 50.0) / 100.0) * 0.04) if n_fc >= 3 else 1.0
    fatt_t = 1.0 + (((forma_t_pct - 50.0) / 100.0) * 0.04) if n_ft >= 3 else 1.0

    m_c = media_pesata(df_sub["Punti_Casa"].values, df_sub["Peso"].values)
    m_t = media_pesata(df_sub["Punti_Trasferta"].values, df_sub["Peso"].values)

    c_home = df_sub[df_sub["Squadra_Casa"] == sq_casa]
    t_away = df_sub[df_sub["Squadra_Trasferta"] == sq_trasf]
    c_all = df_sub[(df_sub["Squadra_Casa"] == sq_casa) | (df_sub["Squadra_Trasferta"] == sq_casa)]
    t_all = df_sub[(df_sub["Squadra_Casa"] == sq_trasf) | (df_sub["Squadra_Trasferta"] == sq_trasf)]

    if len(c_all) == 0 or len(t_all) == 0 or m_c == 0 or m_t == 0:
        pt_c, pt_t = 112.0, 109.0
    else:
        prior = 5.0
        w_ch = float(np.sum(c_home["Peso"].values)) if len(c_home) > 0 else 0.0
        w_ta = float(np.sum(t_away["Peso"].values)) if len(t_away) > 0 else 0.0

        att_c_loc = (media_pesata(c_home["Punti_Casa"].values, c_home["Peso"].values) / m_c) if len(c_home) > 0 else 1.0
        dif_c_loc = (media_pesata(c_home["Punti_Trasferta"].values, c_home["Peso"].values) / m_t) if len(c_home) > 0 else 1.0

        att_t_loc = (media_pesata(t_away["Punti_Trasferta"].values, t_away["Peso"].values) / m_t) if len(t_away) > 0 else 1.0
        dif_t_loc = (media_pesata(t_away["Punti_Casa"].values, t_away["Peso"].values) / m_c) if len(t_away) > 0 else 1.0

        att_c = (w_ch * att_c_loc + prior * 1.0) / (w_ch + prior)
        dif_c = (w_ch * dif_c_loc + prior * 1.0) / (w_ch + prior)
        att_t = (w_ta * att_t_loc + prior * 1.0) / (w_ta + prior)
        dif_t = (w_ta * dif_t_loc + prior * 1.0) / (w_ta + prior)

        pt_c = max(85.0, att_c * dif_t * m_c * fatt_c)
        pt_t = max(85.0, att_t * dif_c * m_t * fatt_t)

    pt_tot = pt_c + pt_t
    diff_att = pt_c - pt_t

    recent_lg = df_sub.tail(350)
    sigma_diff = float(recent_lg["Diff_Punti"].std()) if len(recent_lg) > 20 else 13.5
    sigma_tot = float(recent_lg["Totale_Punti"].std()) if len(recent_lg) > 20 else 18.5

    p1 = (1.0 - norm_cdf(0.0, diff_att, sigma_diff)) * 100.0
    p2 = 100.0 - p1

    base_line = round(pt_tot * 2) / 2.0 - 0.5
    lines = [base_line - 6.0, base_line - 3.0, base_line, base_line + 3.0, base_line + 6.0]
    ou_dict = {}
    for ln in lines:
        p_ov = (1.0 - norm_cdf(ln, pt_tot, sigma_tot)) * 100.0
        ou_dict[ln] = {"Over": p_ov, "Under": 100.0 - p_ov}

    hcp_list = [-8.5, -5.5, -3.5, +3.5, +5.5, +8.5]
    hcp_dict = {}
    for hcp in hcp_list:
        hcp_dict[hcp] = (1.0 - norm_cdf(-hcp, diff_att, sigma_diff)) * 100.0

    # Tip consigliati tra le 2 squadre
    tips = []
    if p1 >= 60.0:
        tips.append(f"1 {sq_casa} ({p1:.0f}%)")
    elif p2 >= 60.0:
        tips.append(f"2 {sq_trasf} ({p2:.0f}%)")
    elif p1 >= 52.0:
        tips.append(f"1 Handicap +4.5 {sq_casa} ({hcp_dict.get(+3.5, p1):.0f}%)")
    else:
        tips.append(f"2 Handicap +4.5 {sq_trasf} ({100.0 - hcp_dict.get(-3.5, p1):.0f}%)")

    # Miglior Over / Under totale
    ln_low = base_line - 4.0
    ln_high = base_line + 4.0
    p_ov_safe = (1.0 - norm_cdf(ln_low, pt_tot, sigma_tot)) * 100.0
    p_un_safe = norm_cdf(ln_high, pt_tot, sigma_tot) * 100.0
    if p_ov_safe >= p_un_safe:
        tips.append(f"Over {ln_low:.1f} Punti ({p_ov_safe:.0f}%, attesi {pt_tot:.1f})")
    else:
        tips.append(f"Under {ln_high:.1f} Punti ({p_un_safe:.0f}%, attesi {pt_tot:.1f})")

    # Punti squadra casa e trasferta
    ln_c = np.floor(pt_c - 4.0) + 0.5
    p_c_ov = (1.0 - norm_cdf(ln_c, pt_c, 11.5)) * 100.0
    if p_c_ov >= 60.0:
        tips.append(f"{sq_casa} Over {ln_c:.1f} Pt ({p_c_ov:.0f}%, attesi {pt_c:.1f})")

    ln_t = np.floor(pt_t - 4.0) + 0.5
    p_t_ov = (1.0 - norm_cdf(ln_t, pt_t, 11.5)) * 100.0
    if p_t_ov >= 60.0:
        tips.append(f"{sq_trasf} Over {ln_t:.1f} Pt ({p_t_ov:.0f}%, attesi {pt_t:.1f})")

    # Handicap interessante se c'è favorita netta
    if diff_att >= 6.5:
        p_h = hcp_dict[-3.5]
        if p_h >= 58.0:
            tips.append(f"{sq_casa} -3.5 Handicap ({p_h:.0f}%)")
    elif diff_att <= -6.5:
        p_h2 = 100.0 - hcp_dict[+3.5]
        if p_h2 >= 58.0:
            tips.append(f"{sq_trasf} -3.5 Handicap ({p_h2:.0f}%)")

    bet_builder = _costruisci_bet_builder_nba(
        sq_casa, sq_trasf, pt_c, pt_t, pt_tot, diff_att, p1, p2,
        ou_dict, hcp_dict, min_prob_leg=min_prob_bb
    )

    return {
        "pt_c": pt_c,
        "pt_t": pt_t,
        "pt_tot": pt_tot,
        "diff_att": diff_att,
        "forma_c_pct": forma_c_pct,
        "forma_t_pct": forma_t_pct,
        "p1": p1,
        "p2": p2,
        "ou_dict": ou_dict,
        "hcp_dict": hcp_dict,
        "tips": tips,
        "bet_builder": bet_builder,
    }


def genera_consigli_giocatori_match(df_players, sq_casa, sq_trasf, n_ultime=15, min_minuti=22.0):
    """
    Analizza i giocatori attivi delle due squadre (es. rotazione principale >= min_minuti)
    e restituisce i migliori consigli su Punti, Rimbalzi, Assist, Triple (3PM), Tiri da 2 (2PM) e PRA.
    """
    if df_players.empty:
        return pd.DataFrame(), []

    cutoff_dt = df_players["Data_dt"].max() - timedelta(days=90)
    recent_p = df_players[df_players["Data_dt"] >= cutoff_dt].copy()
    if recent_p.empty:
        recent_p = df_players.tail(15000).copy()

    # Trova l'ultima squadra di ciascun giocatore
    latest_team = recent_p.sort_values("Data_dt").groupby("playerName")["Team_Full"].last()
    giocatori_match = latest_team[latest_team.isin([sq_casa, sq_trasf])].index.tolist()

    mercati_prop = [
        ("Punti", "points", 1.0),
        ("Rimbalzi", "reboundsTotal", 1.0),
        ("Assist", "assists", 0.5),
        ("Triple (3PM)", "threePointersMade", 0.5),
        ("Tiri da 2 (2PM)", "twoPointersMade", 0.5),
        ("P+R+A (PRA)", "PRA", 1.5),
    ]

    righe_prop = []
    for pl in giocatori_match:
        sub = df_players[(df_players["playerName"] == pl) & (df_players["Team_Full"].isin([sq_casa, sq_trasf]))].tail(n_ultime)
        if len(sub) < 5:
            continue
        avg_min = float(sub["numMinutes"].mean())
        if avg_min < min_minuti:
            continue

        sq_pl = str(sub["Team_Full"].iloc[-1])

        for label_m, col_m, margin_safe in mercati_prop:
            vals = sub[col_m].astype(float).values
            media_v = float(np.mean(vals))
            if media_v < 1.8:
                continue
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0

            # Linea prudente "Over" leggermente sotto la media per alta probabilita
            linea_ov = max(0.5, np.floor(media_v - margin_safe) + 0.5)
            hit_emp = float(np.mean(vals > linea_ov)) * 100.0
            prob_mod = (1.0 - norm_cdf(linea_ov, media_v, max(std_v, 0.7))) * 100.0
            prob_stim = 0.65 * hit_emp + 0.35 * prob_mod

            if prob_stim >= 66.0 and hit_emp >= 60.0:
                righe_prop.append({
                    "Giocatore": pl,
                    "Squadra": sq_pl,
                    "Min. Medi": round(avg_min, 1),
                    "Giocata Consigliata": f"{pl} Over {linea_ov:.1f} {label_m}",
                    "Mercato": label_m,
                    "Linea": linea_ov,
                    "Media Ult. N": round(media_v, 1),
                    "Hit Rate %": round(hit_emp, 1),
                    "Prob. Stimata %": round(prob_stim, 1),
                    "Quota Equa": round(100.0 / max(prob_stim, 1.0), 2),
                })

    if not righe_prop:
        return pd.DataFrame(), []

    df_out = pd.DataFrame(righe_prop).sort_values(["Prob. Stimata %", "Hit Rate %"], ascending=False).reset_index(drop=True)
    # Per la fascia badge superiore prendiamo max 1-2 giocate migliori per giocatore
    top_badges = (
        df_out.drop_duplicates(subset=["Giocatore"])
        .head(8)
        .apply(lambda r: f"{r['Giocata Consigliata']} ({r['Prob. Stimata %']:.0f}% | media {r['Media Ult. N']})", axis=1)
        .tolist()
    )
    return df_out, top_badges


def valuta_tip_nba_su_match(tip_str, pt_c, pt_t, sq_casa, sq_trasf):
    t = str(tip_str).strip()
    tot = pt_c + pt_t
    diff = pt_c - pt_t

    m_1 = re.match(r"^1\s+(.+?)\s*\(", t)
    if m_1 and "Handicap" not in t:
        return bool(pt_c > pt_t)

    m_2 = re.match(r"^2\s+(.+?)\s*\(", t)
    if m_2 and "Handicap" not in t:
        return bool(pt_t > pt_c)

    m_hcp = re.search(r"([+-][0-9]+(?:\.[0-9]+)?)\s+Handicap", t)
    if m_hcp:
        val_hcp = float(m_hcp.group(1))
        if t.startswith(sq_casa) or t.startswith("1 "):
            return bool((diff + val_hcp) > 0)
        if t.startswith(sq_trasf) or t.startswith("2 "):
            return bool((-diff + val_hcp) > 0)

    m_ov_tot = re.match(r"^Over\s+([0-9]+(?:\.[0-9]+)?)\s+Punti", t)
    if m_ov_tot:
        return bool(tot > float(m_ov_tot.group(1)))

    m_un_tot = re.match(r"^Under\s+([0-9]+(?:\.[0-9]+)?)\s+Punti", t)
    if m_un_tot:
        return bool(tot < float(m_un_tot.group(1)))

    m_sq_ov = re.match(r"^(.+?)\s+Over\s+([0-9]+(?:\.[0-9]+)?)\s+Pt", t)
    if m_sq_ov:
        sq_lbl = m_sq_ov.group(1).strip()
        soglia = float(m_sq_ov.group(2))
        if sq_lbl == sq_casa:
            return bool(pt_c > soglia)
        if sq_lbl == sq_trasf:
            return bool(pt_t > soglia)

    return None


@st.cache_data(show_spinner=False)
def calcola_backtest_nba(df_g_json, stagione_target, lambda_val, max_match=100, partite_recenti_json=None):
    df_s = pd.read_json(io.StringIO(df_g_json))
    df_s["Data_dt"] = pd.to_datetime(df_s["Data_dt"], errors="coerce")
    df_s = df_s.dropna(subset=["Data_dt", "Punti_Casa", "Punti_Trasferta"]).sort_values("Data_dt").reset_index(drop=True)

    if partite_recenti_json:
        try:
            df_rec = pd.read_json(io.StringIO(partite_recenti_json))
            if not df_rec.empty:
                df_rec["Data_dt"] = pd.to_datetime(df_rec["Data_dt"], errors="coerce")
                esistenti = set(zip(df_s["Data"].astype(str), df_s["Squadra_Casa"].astype(str), df_s["Squadra_Trasferta"].astype(str)))
                nuove = []
                for _, r in df_rec.iterrows():
                    chiave = (str(r.get("Data", "")), str(r.get("Casa", "")), str(r.get("Trasferta", "")))
                    if chiave not in esistenti and pd.notna(r.get("Punti_Casa_live")) and pd.notna(r.get("Punti_Trasferta_live")):
                        pc = float(r["Punti_Casa_live"])
                        pt = float(r["Punti_Trasferta_live"])
                        nuove.append({
                            "Stagione": stagione_target,
                            "Data": chiave[0],
                            "Data_dt": r["Data_dt"],
                            "Squadra_Casa": chiave[1],
                            "Squadra_Trasferta": chiave[2],
                            "Punti_Casa": pc,
                            "Punti_Trasferta": pt,
                            "Totale_Punti": pc + pt,
                            "Diff_Punti": pc - pt,
                        })
                if nuove:
                    df_s = pd.concat([df_s, pd.DataFrame(nuove)], ignore_index=True).sort_values("Data_dt").reset_index(drop=True)
        except Exception:
            pass

    target_rows = df_s[df_s["Stagione"] == stagione_target].tail(max_match)
    if target_rows.empty:
        target_rows = df_s.tail(min(60, len(df_s)))

    righe_esito = []
    tot_tip = 0
    tip_presi = 0
    brier_terms = []
    mercati_stats = {}

    for idx_m in target_rows.index:
        row = df_s.loc[idx_m]
        hist_prima = df_s.iloc[:idx_m]
        if len(hist_prima) < 80:
            continue
        rif_dt = row["Data_dt"]
        gg_diff = (rif_dt - hist_prima["Data_dt"]).dt.days.values
        df_sub = hist_prima.copy()
        df_sub["Peso"] = np.exp(-lambda_val * np.maximum(gg_diff, 0))

        sq_c = row["Squadra_Casa"]
        sq_t = row["Squadra_Trasferta"]
        res_m = analizza_match_nba(df_sub, sq_c, sq_t)

        pc = float(row["Punti_Casa"])
        pt = float(row["Punti_Trasferta"])
        y1 = 1.0 if pc > pt else 0.0
        brier_terms.append(((res_m["p1"] / 100.0) - y1) ** 2)

        valutazioni = []
        for t in res_m["tips"]:
            ok = valuta_tip_nba_su_match(t, pc, pt, sq_c, sq_t)
            if "Handicap" in t:
                cat = "Handicap"
            elif "Punti" in t:
                cat = "Over/Under Totale"
            elif " Pt " in t:
                cat = "Punti Squadra"
            else:
                cat = "Esito 1/2"

            if ok is not None:
                mercati_stats.setdefault(cat, [0, 0])
                mercati_stats[cat][1] += 1
                tot_tip += 1
                if ok:
                    mercati_stats[cat][0] += 1
                    tip_presi += 1
                    valutazioni.append(f"✅ {t}")
                else:
                    valutazioni.append(f"❌ {t}")
            else:
                valutazioni.append(f"➖ {t}")

        righe_esito.append({
            "Stagione": row["Stagione"],
            "Data": row["Data"],
            "Casa": sq_c,
            "Trasferta": sq_t,
            "Risultato": f"{int(pc)}-{int(pt)} ({int(pc+pt)})",
            "1 / 2 (%)": f"{res_m['p1']:.0f}% / {res_m['p2']:.0f}%",
            "Attesi": f"{res_m['pt_c']:.0f}-{res_m['pt_t']:.0f}",
            "Verifica Tip": " | ".join(valutazioni),
        })

    righe_esito.reverse()
    win_rate = (tip_presi / tot_tip * 100.0) if tot_tip > 0 else 0.0
    brier_score = float(np.mean(brier_terms)) if brier_terms else np.nan
    righe_mercati = [
        {"Mercato": k, "Presi": v[0], "Valutati": v[1], "% Successo": f"{(v[0]/v[1]*100.0):.1f}%" if v[1] > 0 else "-"}
        for k, v in sorted(mercati_stats.items(), key=lambda x: x[1][1], reverse=True)
    ]
    return pd.DataFrame(righe_esito), tot_tip, tip_presi, win_rate, brier_score, pd.DataFrame(righe_mercati)


# -----------------------------
# SIDEBAR: CONTROLLI MOTORE
# -----------------------------
with st.sidebar:
    st.title("⚙️ Controlli Motore NBA")
    st.write("Aggiorna il calendario e i risultati live dal feed:")
    if st.button("🔄 Aggiorna Calendario & Risultati", use_container_width=True):
        st.cache_data.clear()
        st.success("Cache aggiornata! Ricaricamento feed NBA...")

    st.divider()
    anni_storico = st.slider(
        "Finestra storica (anni)",
        min_value=1,
        max_value=8,
        value=5,
        help="Quanti anni passati includere nel calcolo (le gare recenti pesano sempre di più)."
    )
    decadimento = st.select_slider(
        "Peso forma recente vs storico",
        options=["Bilanciato", "Forma Recente ( consigliato )", "Solo Ultimi Mesi"],
        value="Forma Recente ( consigliato )"
    )
    decay_map = {
        "Bilanciato": 0.0025,
        "Forma Recente ( consigliato )": 0.0050,
        "Solo Ultimi Mesi": 0.0100,
    }
    lambda_decay = decay_map[decadimento]

    st.divider()
    min_prob_bb = st.slider(
        "🧩 Soglia min. singola Bet Builder (%)",
        min_value=55,
        max_value=85,
        value=70,
        step=5,
        help="Probabilità minima richiesta per ciascuna delle 2 giocate del Bet Builder."
    )

    st.divider()
    min_minuti_pl = st.slider(
        "⛹️ Minuti medi min. giocatori",
        min_value=12,
        max_value=32,
        value=22,
        step=2,
        help="Filtra solo i giocatori con almeno questi minuti medi per i consigli Prop."
    )


# -----------------------------
# CARICAMENTO DATI E HEADER
# -----------------------------
df_all, df_players = carica_dati_nba()

if df_all.empty:
    st.error("File `nba_games.csv` non trovato nella repository GitHub.")
    st.stop()

data_max = df_all["Data_dt"].max()
data_min = data_max - pd.DateOffset(years=anni_storico)
df = df_all[df_all["Data_dt"] >= data_min].copy()

giorni_passati = (data_max - df["Data_dt"]).dt.days.values
df["Peso"] = np.exp(-lambda_decay * np.maximum(giorni_passati, 0))

st.title("🏀 Analizzatore Match & Tip NBA")
st.caption(f"Database storico: {len(df_all):,} partite | Ultimo risultato registrato: {data_max.strftime('%d/%m/%Y')} | Giocatori: {len(df_players):,} righe")

# -----------------------------
# 3 SCHEDE COME APP_5.PY
# -----------------------------
sezione_prossime, sezione_singola, sezione_verifica = st.tabs([
    "📅 Prossime Partite NBA (Automatico)",
    "🔍 Confronto Dettagliato 2 Squadre & Giocatori",
    "📈 Verifica Tip Passati"
])

prossime_auto = scarica_prossime_partite_nba(giorni_indietro=3, giorni_avanti=7)
partite_combinate = list(prossime_auto)
partite_giocate_recenti = [p for p in prossime_auto if p.get("Stato_raw") == "post"]

tutte_squadre = sorted(df_all["Squadra_Casa"].unique().tolist())

# =============================
# SCHEDA 1: PROSSIME PARTITE NBA (AUTOMATICO)
# =============================
with sezione_prossime:
    st.subheader("🗓️ Partite in Programma & Turno NBA")
    if partite_combinate:
        righe_tab = []
        for m in partite_combinate:
            res = analizza_match_nba(df, m["Casa"], m["Trasferta"], min_prob_bb=min_prob_bb)
            righe_tab.append({
                "Stato": m.get("Stato", "⏳ In programma"),
                "Data": m["Data"],
                "Ora": m["Ora"],
                "Casa": m["Casa"],
                "Trasferta": m["Trasferta"],
                "1 (%)": f"{res['p1']:.1f}%",
                "2 (%)": f"{res['p2']:.1f}%",
                "Punti Attesi": f"{res['pt_c']:.1f} - {res['pt_t']:.1f}",
                "Totale Atteso": f"{res['pt_tot']:.1f}",
                "Bet Builder (2 Giocate)": (
                    " + ".join([f"{l['label']} ({l['prob']:.0f}%)" for l in res["bet_builder"]["legs"]])
                    + f" [Comb: {res['bet_builder']['prob_combinata']:.0f}%]"
                ) if len(res["bet_builder"]["legs"]) >= 2 else f"Nessuna doppia >= {min_prob_bb}%",
                "Tip Consigliati": " | ".join(res["tips"])
            })
        df_prossime = pd.DataFrame(righe_tab)
        st.dataframe(df_prossime, hide_index=True, use_container_width=True)
        st.caption("💡 Puoi selezionare qualsiasi match nella seconda scheda ('Confronto Dettagliato 2 Squadre & Giocatori') per vedere i Tip delle squadre, il Bet Builder e i consigli sui singoli giocatori.")
    else:
        st.info("Nessuna partita trovata al momento nel feed automatico NBA. Usa la seconda scheda per confrontare due squadre.")

# =============================
# SCHEDA 2: CONFRONTO DETTAGLIATO 2 SQUADRE + GIOCATORI
# =============================
with sezione_singola:
    default_casa = "Boston Celtics" if "Boston Celtics" in tutte_squadre else tutte_squadre[0]
    default_trasf = "Los Angeles Lakers" if "Los Angeles Lakers" in tutte_squadre else tutte_squadre[1]

    if partite_combinate:
        opzioni_cal = ["-- Selezione manuale --"] + [
            f"{m['Data']} ({m['Ora']}) - {m['Casa']} vs {m['Trasferta']} [{m.get('Stato', '')}]"
            for m in partite_combinate
        ]
        scelta_calendario = st.selectbox(
            "⚡ Selezione rapida dalle partite in programma (oppure scegli manualmente sotto):",
            opzioni_cal
        )
        if scelta_calendario != "-- Selezione manuale --":
            idx_p = opzioni_cal.index(scelta_calendario) - 1
            if partite_combinate[idx_p]["Casa"] in tutte_squadre:
                default_casa = partite_combinate[idx_p]["Casa"]
            if partite_combinate[idx_p]["Trasferta"] in tutte_squadre:
                default_trasf = partite_combinate[idx_p]["Trasferta"]

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        sq_casa = st.selectbox("🏠 Squadra di Casa", tutte_squadre, index=tutte_squadre.index(default_casa))
    with col_s2:
        sq_trasf = st.selectbox("✈️ Squadra in Trasferta", tutte_squadre, index=tutte_squadre.index(default_trasf))

    if sq_casa == sq_trasf:
        st.warning("Seleziona due squadre diverse per avviare il confronto.")
        st.stop()

    res = analizza_match_nba(df, sq_casa, sq_trasf, min_prob_bb=min_prob_bb)
    p1, p2 = res["p1"], res["p2"]
    pt_c, pt_t, pt_tot, diff_att = res["pt_c"], res["pt_t"], res["pt_tot"], res["diff_att"]

    st.divider()
    st.subheader(f"📊 Probabilità Esito Finale: {sq_casa} vs {sq_trasf}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(f"1 ({sq_casa})", f"{p1:.1f}%")
    c2.metric(f"2 ({sq_trasf})", f"{p2:.1f}%")
    c3.metric("Punti Attesi", f"{pt_c:.1f} - {pt_t:.1f}")
    c4.metric("Totale Punti Atteso", f"{pt_tot:.1f}")
    c5.metric("Margine Atteso", f"{diff_att:+.1f} pt")

    fig_12 = go.Figure()
    fig_12.add_trace(go.Bar(
        y=["Esito"], x=[p1], name=f"1 - {sq_casa} ({p1:.1f}%)", orientation="h",
        marker_color="#2CEAA3", text=f"1: {p1:.1f}%", textposition="inside"
    ))
    fig_12.add_trace(go.Bar(
        y=["Esito"], x=[p2], name=f"2 - {sq_trasf} ({p2:.1f}%)", orientation="h",
        marker_color="#EF476F", text=f"2: {p2:.1f}%", textposition="inside"
    ))
    fig_12.update_layout(
        barmode="stack", height=110, margin=dict(l=0, r=0, t=10, b=10),
        xaxis=dict(showticklabels=False, range=[0, 100]), yaxis=dict(showticklabels=False),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5)
    )
    st.plotly_chart(fig_12, use_container_width=True)

    # 1) TIP CONSIGLIATI TRA LE 2 SQUADRE
    st.subheader("🎯 Tip Suggeriti dal Modello (Squadre)")
    html_tips = "".join([f'<span class="tip-badge">✅ {t}</span>' for t in res["tips"]])
    st.markdown(html_tips, unsafe_allow_html=True)

    # 2) BET BUILDER
    st.subheader("🧩 Bet Builder (2 Giocate ad Alta Probabilità)")
    bb_data = res.get("bet_builder", {})
    bb_legs = bb_data.get("legs", [])
    bb_comb = bb_data.get("prob_combinata", 0.0)
    if len(bb_legs) >= 2:
        legs_html = "".join([
            f'<span class="bb-leg">🎯 {idx+1}. {leg["label"]} — <b>{leg["prob"]:.1f}%</b></span>'
            for idx, leg in enumerate(bb_legs)
        ])
        st.markdown(
            f'<div class="bet-builder-box">'
            f'<div style="color:#E2E8F0;font-size:0.95rem;margin-bottom:8px;">Combinazione consigliata su due mercati distinti (probabilità stimata combinata: <b style="color:#38BDF8;">{bb_comb:.1f}%</b>)</div>'
            f'{legs_html}'
            f'</div>',
            unsafe_allow_html=True
        )
    elif len(bb_legs) == 1:
        st.info(f"Solo 1 giocata supera la soglia del **{min_prob_bb}%**: **{bb_legs[0]['label']}** ({bb_legs[0]['prob']:.1f}%).")
    else:
        st.warning(f"Nessuna giocata supera la soglia minima del **{min_prob_bb}%** per questo match.")

    st.divider()

    # 3) SEZIONE CONSIGLI GIOCATORI DEL MATCH
    st.subheader(f"⛹️ Consigli Giocatori (Player Props: {sq_casa} vs {sq_trasf})")
    if df_players.empty:
        st.info("File `nba_players.csv` non trovato nella repository.")
    else:
        col_p_opt1, col_p_opt2 = st.columns([1.5, 2.5])
        with col_p_opt1:
            n_ultime_pl = st.selectbox("Campione partite recenti giocatore", [10, 15, 20, 30], index=1)
        with col_p_opt2:
            mercati_filtro = st.multiselect(
                "Filtra mercati giocatori",
                ["Punti", "Rimbalzi", "Assist", "Triple (3PM)", "Tiri da 2 (2PM)", "P+R+A (PRA)"],
                default=["Punti", "Rimbalzi", "Assist", "Triple (3PM)", "Tiri da 2 (2PM)", "P+R+A (PRA)"]
            )

        df_props, top_player_badges = genera_consigli_giocatori_match(
            df_players, sq_casa, sq_trasf, n_ultime=n_ultime_pl, min_minuti=float(min_minuti_pl)
        )

        if not df_props.empty and mercati_filtro:
            df_props_filt = df_props[df_props["Mercato"].isin(mercati_filtro)].copy()
        else:
            df_props_filt = df_props

        if not df_props_filt.empty:
            top_badges_filt = (
                df_props_filt.drop_duplicates(subset=["Giocatore"])
                .head(8)
                .apply(lambda r: f"{r['Giocata Consigliata']} ({r['Prob. Stimata %']:.0f}% | media {r['Media Ult. N']})", axis=1)
                .tolist()
            )
            html_pl = "".join([f'<span class="player-badge">⛹️ {b}</span>' for b in top_badges_filt])
            st.markdown(html_pl, unsafe_allow_html=True)

            with st.expander("📋 Tabella Completa Consigli Giocatori & Statistiche", expanded=True):
                st.dataframe(
                    df_props_filt[[
                        "Giocatore", "Squadra", "Min. Medi", "Giocata Consigliata",
                        "Media Ult. N", "Hit Rate %", "Prob. Stimata %", "Quota Equa"
                    ]],
                    hide_index=True,
                    use_container_width=True
                )
        else:
            st.info("Nessun giocatore supera le soglie selezionate per questo incontro. Prova ad abbassare i minuti medi nella barra laterale.")

    st.divider()

    # 4) CONFRONTO STATISTICO E LINEA OVER/UNDER
    col_g1, col_g2 = st.columns([3, 2])
    with col_g1:
        st.subheader("📈 Linee Over / Under Punti Totali")
        df_ou_tab = pd.DataFrame([
            {
                "Linea Punti": f"{ln:.1f}",
                "Over (%)": f"{vals['Over']:.1f}%",
                "Under (%)": f"{vals['Under']:.1f}%",
                "Quota Equa Over": f"{100.0 / max(vals['Over'], 1.0):.2f}",
                "Quota Equa Under": f"{100.0 / max(vals['Under'], 1.0):.2f}",
            }
            for ln, vals in res["ou_dict"].items()
        ])
        st.dataframe(df_ou_tab, hide_index=True, use_container_width=True)

    with col_g2:
        st.subheader("📋 Riepilogo Numerico")
        df_riep = pd.DataFrame({
            "Statistica": ["Punti Attesi", "Forma Ruolo (Ult. 8)", "Probabilità Vittoria", "Handicap -3.5", "Handicap +3.5"],
            sq_casa: [
                f"{pt_c:.1f}",
                f"{res['forma_c_pct']:.0f}%",
                f"{p1:.1f}%",
                f"{res['hcp_dict'][-3.5]:.1f}%",
                f"{res['hcp_dict'][+3.5]:.1f}%",
            ],
            sq_trasf: [
                f"{pt_t:.1f}",
                f"{res['forma_t_pct']:.0f}%",
                f"{p2:.1f}%",
                f"{100.0 - res['hcp_dict'][+3.5]:.1f}%",
                f"{100.0 - res['hcp_dict'][-3.5]:.1f}%",
            ],
        })
        st.dataframe(df_riep, hide_index=True, use_container_width=True)

    st.divider()

    tab_h2h, tab_hc, tab_at = st.tabs([
        "⚔️ Ultimi Scontri Diretti",
        f"🏠 Ultime 5 in Casa ({sq_casa})",
        f"✈️ Ultime 5 in Trasferta ({sq_trasf})"
    ])
    cols_v = ["Stagione", "Data", "Squadra_Casa", "Punti_Casa", "Punti_Trasferta", "Squadra_Trasferta", "Totale_Punti"]

    with tab_h2h:
        h2h = df_all[
            ((df_all["Squadra_Casa"] == sq_casa) & (df_all["Squadra_Trasferta"] == sq_trasf)) |
            ((df_all["Squadra_Casa"] == sq_trasf) & (df_all["Squadra_Trasferta"] == sq_casa))
        ].tail(10).iloc[::-1]
        st.dataframe(h2h[cols_v], hide_index=True, use_container_width=True)

    with tab_hc:
        last_c = df_all[df_all["Squadra_Casa"] == sq_casa].tail(5).iloc[::-1]
        st.dataframe(last_c[cols_v], hide_index=True, use_container_width=True)

    with tab_at:
        last_t = df_all[df_all["Squadra_Trasferta"] == sq_trasf].tail(5).iloc[::-1]
        st.dataframe(last_t[cols_v], hide_index=True, use_container_width=True)

# =============================
# SCHEDA 3: VERIFICA TIP PASSATI
# =============================
with sezione_verifica:
    st.subheader("📈 Verifica Storica dei Tip Suggeriti")
    st.caption("Calcolo point-in-time: per ogni partita già conclusa il modello usa solo i dati disponibili fino a quel momento, includendo anche i risultati appena conclusi del turno.")

    stagioni_disp = sorted(df_all["Stagione"].unique().tolist(), reverse=True)
    st_corrente = calcola_stagione_nba_corrente()
    default_st_idx = stagioni_disp.index(st_corrente) if st_corrente in stagioni_disp else 0

    col_v1, col_v2 = st.columns([2, 1])
    with col_v1:
        st_scelta = st.selectbox("Seleziona stagione da verificare", stagioni_disp, index=default_st_idx)
    with col_v2:
        n_match_ver = st.slider("Ultime partite analizzate", min_value=20, max_value=150, value=80, step=10)

    cols_bt = ["Stagione", "Data", "Data_dt", "Squadra_Casa", "Squadra_Trasferta", "Punti_Casa", "Punti_Trasferta", "Totale_Punti", "Diff_Punti"]
    df_json_cache = df_all[cols_bt].to_json()
    giocate_rec_json = pd.DataFrame(partite_giocate_recenti).to_json() if partite_giocate_recenti else None

    with st.spinner("Calcolo verifica storica in corso..."):
        df_ver, tot_t, presi_t, perc_t, brier_t, df_mercati = calcola_backtest_nba(
            df_json_cache,
            st_scelta,
            lambda_decay,
            max_match=n_match_ver,
            partite_recenti_json=giocate_rec_json
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tip Valutati", tot_t)
    m2.metric("Tip Andati a Segno", presi_t)
    m3.metric("Percentuale Successo", f"{perc_t:.1f}%")
    m4.metric("Brier Score (più basso = meglio)", f"{brier_t:.3f}" if pd.notna(brier_t) else "-")

    if not df_mercati.empty:
        with st.expander("📊 Dettaglio Successo per Mercato", expanded=False):
            st.dataframe(df_mercati, hide_index=True, use_container_width=True)

    if not df_ver.empty:
        st.dataframe(df_ver, hide_index=True, use_container_width=True)
    else:
        st.info("Nessun match valido trovato per la stagione selezionata.")

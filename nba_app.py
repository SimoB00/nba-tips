import os
import math
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ModuleNotFoundError:
    go = None
    HAS_PLOTLY = False

st.set_page_config(
    page_title="Analizzatore Match & Tip NBA",
    page_icon="🏀",
    layout="wide"
)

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


def norm_team(name):
    s = str(name).strip()
    if s in TEAM_NAME_MAP:
        return TEAM_NAME_MAP[s]
    for k, v in TEAM_NAME_MAP.items():
        if k.lower() == s.lower():
            return v
    return s


# -----------------------------
# CARICAMENTO DATI
# -----------------------------
@st.cache_data(show_spinner=False)
def load_games():
    candidates = ["nba_games.csv", "nba_games_snello.csv", "Games.csv"]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        return pd.DataFrame(), None
    df = pd.read_csv(path, low_memory=False)
    df["dt"] = pd.to_datetime(df["gameDate"], errors="coerce")
    df = df.dropna(subset=["dt"]).copy()
    if "gameType" in df.columns:
        df = df[~df["gameType"].isin(["Preseason", "Pre Season", "All-Star Game"])].copy()
    df["homeTeam"] = (df["hometeamCity"].fillna("") + " " + df["hometeamName"].fillna("")).str.strip().apply(norm_team)
    df["awayTeam"] = (df["awayteamCity"].fillna("") + " " + df["awayteamName"].fillna("")).str.strip().apply(norm_team)
    df["homeScore"] = pd.to_numeric(df["homeScore"], errors="coerce")
    df["awayScore"] = pd.to_numeric(df["awayScore"], errors="coerce")
    df = df.dropna(subset=["homeScore", "awayScore"]).copy()
    df["totalPoints"] = df["homeScore"] + df["awayScore"]
    df["pointDiff"] = df["homeScore"] - df["awayScore"]
    df["season"] = np.where(
        df["dt"].dt.month >= 8,
        df["dt"].dt.year.astype(str) + "-" + (df["dt"].dt.year + 1).astype(str),
        (df["dt"].dt.year - 1).astype(str) + "-" + df["dt"].dt.year.astype(str),
    )
    df = df.sort_values(["dt", "gameId"]).reset_index(drop=True)
    return df, path


@st.cache_data(show_spinner=False)
def load_players():
    candidates = ["nba_players.csv", "nba_players_snello.csv"]
    path = next((p for p in candidates if os.path.exists(p)), None)
    if path is None:
        return pd.DataFrame(), None
    df = pd.read_csv(path, low_memory=False)
    df["dt"] = pd.to_datetime(df["gameDate"], errors="coerce")
    df = df.dropna(subset=["dt"]).copy()
    df["numMinutes"] = pd.to_numeric(df["numMinutes"], errors="coerce").fillna(0)
    df = df[df["numMinutes"] > 0].copy()
    if "twoPointersMade" not in df.columns and {"fieldGoalsMade", "threePointersMade"}.issubset(df.columns):
        df["twoPointersMade"] = df["fieldGoalsMade"] - df["threePointersMade"]
    if "twoPointersAttempted" not in df.columns and {"fieldGoalsAttempted", "threePointersAttempted"}.issubset(df.columns):
        df["twoPointersAttempted"] = df["fieldGoalsAttempted"] - df["threePointersAttempted"]
    df["Team_Full"] = (
        df["playerteamName"].astype(str).str.strip().map(SHORT_TO_FULL)
        .fillna(df["playerteamName"].astype(str).str.strip().apply(norm_team))
    )
    df["PRA"] = df["points"] + df["reboundsTotal"] + df["assists"]
    df["PR"] = df["points"] + df["reboundsTotal"]
    df["PA"] = df["points"] + df["assists"]
    df["RA"] = df["reboundsTotal"] + df["assists"]
    df = df.sort_values(["dt", "gameId"]).reset_index(drop=True)
    return df, path


# -----------------------------
# FUNZIONI PROBABILISTICA & MODELLO SQUADRE
# -----------------------------
def norm_cdf(x, mu, sigma):
    if sigma <= 1e-6:
        return 1.0 if x >= mu else 0.0
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + math.erf(z))


def weighted_mean(vals, decay=0.96):
    n = len(vals)
    if n == 0:
        return np.nan
    weights = np.array([decay ** (n - 1 - i) for i in range(n)], dtype=float)
    return float(np.sum(vals * weights) / np.sum(weights))


def predict_matchup(df_hist, home_team, away_team, n_recent=25):
    if df_hist.empty:
        return None

    recent_league = df_hist.tail(400)
    lg_home_avg = float(recent_league["homeScore"].mean())
    lg_away_avg = float(recent_league["awayScore"].mean())
    lg_tot_std = float(recent_league["totalPoints"].std()) if len(recent_league) > 10 else 18.0
    lg_diff_std = float(recent_league["pointDiff"].std()) if len(recent_league) > 10 else 13.5

    h_all = df_hist[(df_hist["homeTeam"] == home_team) | (df_hist["awayTeam"] == home_team)].tail(n_recent)
    a_all = df_hist[(df_hist["homeTeam"] == away_team) | (df_hist["awayTeam"] == away_team)].tail(n_recent)
    h_home = df_hist[df_hist["homeTeam"] == home_team].tail(max(10, n_recent // 2))
    a_away = df_hist[df_hist["awayTeam"] == away_team].tail(max(10, n_recent // 2))

    if len(h_all) < 3 or len(a_all) < 3:
        return None

    def team_pf_pa(sub, team):
        pf = np.where(sub["homeTeam"] == team, sub["homeScore"], sub["awayScore"])
        pa = np.where(sub["homeTeam"] == team, sub["awayScore"], sub["homeScore"])
        return weighted_mean(pf), weighted_mean(pa)

    h_pf_all, h_pa_all = team_pf_pa(h_all, home_team)
    a_pf_all, a_pa_all = team_pf_pa(a_all, away_team)

    h_pf_loc = weighted_mean(h_home["homeScore"].values) if len(h_home) >= 3 else h_pf_all
    h_pa_loc = weighted_mean(h_home["awayScore"].values) if len(h_home) >= 3 else h_pa_all
    a_pf_loc = weighted_mean(a_away["awayScore"].values) if len(a_away) >= 3 else a_pf_all
    a_pa_loc = weighted_mean(a_away["homeScore"].values) if len(a_away) >= 3 else a_pa_all

    h_off = 0.55 * h_pf_loc + 0.45 * h_pf_all
    h_def = 0.55 * h_pa_loc + 0.45 * h_pa_all
    a_off = 0.55 * a_pf_loc + 0.45 * a_pf_all
    a_def = 0.55 * a_pa_loc + 0.45 * a_pa_all

    exp_home = ((h_off / max(lg_home_avg, 80)) * (a_def / max(lg_home_avg, 80))) * lg_home_avg
    exp_away = ((a_off / max(lg_away_avg, 80)) * (h_def / max(lg_away_avg, 80))) * lg_away_avg

    exp_total = exp_home + exp_away
    exp_diff = exp_home - exp_away

    p_home_win = 1.0 - norm_cdf(0.0, exp_diff, lg_diff_std)
    p_away_win = 1.0 - p_home_win

    base_line = round(exp_total * 2) / 2.0 - 0.5
    ou_lines = [base_line - 6.0, base_line - 3.0, base_line, base_line + 3.0, base_line + 6.0]
    ou_probs = {}
    for line in ou_lines:
        p_over = 1.0 - norm_cdf(line, exp_total, lg_tot_std)
        ou_probs[line] = {"Over": p_over, "Under": 1.0 - p_over}

    spread_lines = [-7.5, -5.5, -3.5, -1.5, +1.5, +3.5, +5.5, +7.5]
    spread_probs = {}
    for hcp in spread_lines:
        p_cov = 1.0 - norm_cdf(-hcp, exp_diff, lg_diff_std)
        spread_probs[hcp] = p_cov

    candidates = [
        {"Mercato": "1 (Casa)", "Pick": f"1 ({home_team})", "Prob": p_home_win, "Tipo": "1", "Linea": 0.0},
        {"Mercato": "2 (Ospite)", "Pick": f"2 ({away_team})", "Prob": p_away_win, "Tipo": "2", "Linea": 0.0},
    ]
    for line in [base_line - 3.0, base_line, base_line + 3.0]:
        p_ov = ou_probs[line]["Over"]
        p_un = ou_probs[line]["Under"]
        candidates.append({"Mercato": f"Over {line:.1f}", "Pick": f"Over {line:.1f}", "Prob": p_ov, "Tipo": "OVER", "Linea": line})
        candidates.append({"Mercato": f"Under {line:.1f}", "Pick": f"Under {line:.1f}", "Prob": p_un, "Tipo": "UNDER", "Linea": line})

    for hcp in [-5.5, -2.5, +2.5, +5.5]:
        p_c = 1.0 - norm_cdf(-hcp, exp_diff, lg_diff_std)
        lbl = f"1 ({hcp:+.1f})"
        candidates.append({"Mercato": lbl, "Pick": lbl, "Prob": p_c, "Tipo": "HCP_HOME", "Linea": hcp})

    candidates = sorted(candidates, key=lambda x: x["Prob"], reverse=True)

    return {
        "homeTeam": home_team,
        "awayTeam": away_team,
        "exp_home": exp_home,
        "exp_away": exp_away,
        "exp_total": exp_total,
        "exp_diff": exp_diff,
        "p_home": p_home_win,
        "p_away": p_away_win,
        "ou_probs": ou_probs,
        "spread_probs": spread_probs,
        "tips": candidates,
        "h_recent": h_all.tail(10),
        "a_recent": a_all.tail(10),
    }


def evaluate_tip_outcome(tip, home_score, away_score):
    tot = home_score + away_score
    diff = home_score - away_score
    t = tip["Tipo"]
    line = tip["Linea"]
    if t == "1":
        return 1 if home_score > away_score else 0
    if t == "2":
        return 1 if away_score > home_score else 0
    if t == "OVER":
        return 1 if tot > line else 0
    if t == "UNDER":
        return 1 if tot < line else 0
    if t == "HCP_HOME":
        return 1 if (diff + line) > 0 else 0
    return 0


# -----------------------------
# CONSIGLI GIOCATORI (TUTTE LE VOCI INCLUSA OVER PUNTI)
# -----------------------------
PROP_MARKETS = [
    ("Punti", "points", 1.5, 1.0),
    ("Rimbalzi", "reboundsTotal", 1.5, 1.0),
    ("Assist", "assists", 1.2, 0.5),
    ("Triple (3PM)", "threePointersMade", 0.8, 0.5),
    ("Tiri da 2 (2PM)", "twoPointersMade", 1.2, 0.5),
    ("P+R+A (PRA)", "PRA", 3.0, 1.5),
]


def calc_player_prop_for_stat(vals, label_m, margin_safe):
    if len(vals) == 0:
        return None
    media_v = float(np.mean(vals))
    med_v = float(np.median(vals))
    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0
    # Linea conservativa ancorata al minimo tra media - margine e mediana
    linea_ov = max(0.5, np.floor(min(media_v - margin_safe, med_v)) + 0.5)
    hit_emp = float(np.mean(vals > linea_ov)) * 100.0
    prob_mod = (1.0 - norm_cdf(linea_ov, media_v, max(std_v, 0.8))) * 100.0
    prob_stim = 0.65 * hit_emp + 0.35 * prob_mod
    return {
        "Mercato": label_m,
        "Linea": float(linea_ov),
        "Media": round(media_v, 1),
        "Mediana": round(med_v, 1),
        "Hit Rate %": round(hit_emp, 1),
        "Prob. Stimata %": round(prob_stim, 1),
        "Quota Equa": round(100.0 / max(prob_stim, 1.0), 2),
        "Giocata": f"Over {linea_ov:.1f} {label_m}",
    }


def genera_consigli_giocatori_match(
    df_players, home_team, away_team, n_ultime=15, min_minuti=18.0, min_prob=50.0, min_hit=50.0
):
    if df_players.empty:
        return pd.DataFrame()

    cutoff_dt = df_players["dt"].max() - timedelta(days=120)
    recent_p = df_players[df_players["dt"] >= cutoff_dt].copy()
    if recent_p.empty:
        recent_p = df_players.tail(15000).copy()

    latest_team = recent_p.sort_values("dt").groupby("playerName")["Team_Full"].last()
    giocatori_match = latest_team[latest_team.isin([home_team, away_team])].index.tolist()

    righe = []
    for pl in giocatori_match:
        sub = df_players[
            (df_players["playerName"] == pl) & (df_players["Team_Full"].isin([home_team, away_team]))
        ].tail(n_ultime)
        if len(sub) < 4:
            continue
        avg_min = float(sub["numMinutes"].mean())
        if avg_min < min_minuti:
            continue

        sq_pl = str(sub["Team_Full"].iloc[-1])
        for label_m, col_m, min_avg_req, margin_safe in PROP_MARKETS:
            if col_m not in sub.columns:
                continue
            vals = sub[col_m].astype(float).values
            if float(np.mean(vals)) < min_avg_req:
                continue
            info = calc_player_prop_for_stat(vals, label_m, margin_safe)
            if info is None:
                continue
            if info["Prob. Stimata %"] >= min_prob and info["Hit Rate %"] >= min_hit:
                righe.append({
                    "Giocatore": pl,
                    "Squadra": sq_pl,
                    "Min. Medi": round(avg_min, 1),
                    "Giocata Consigliata": f"{pl} {info['Giocata']}",
                    "Mercato": info["Mercato"],
                    "Linea": info["Linea"],
                    "Media Ult. N": info["Media"],
                    "Hit Rate %": info["Hit Rate %"],
                    "Prob. Stimata %": info["Prob. Stimata %"],
                    "Quota Equa": info["Quota Equa"],
                })

    if not righe:
        return pd.DataFrame()
    return pd.DataFrame(righe).sort_values(["Prob. Stimata %", "Hit Rate %"], ascending=False).reset_index(drop=True)


# -----------------------------
# CARICAMENTO E HEADER
# -----------------------------
df_games, games_file = load_games()
df_players, players_file = load_players()

st.title("🏀 Analizzatore Match & Tip NBA")

if df_games.empty:
    st.error("File `nba_games.csv` non trovato nella repository. Assicurati di averlo caricato su GitHub.")
    st.stop()

last_dt_str = df_games["dt"].max().strftime("%d/%m/%Y")
players_info = f" | Giocatori: {len(df_players):,} righe" if not df_players.empty else " | Giocatori: file non trovato"
st.caption(f"Database storico: {len(df_games):,} partite | Ultimo risultato registrato: {last_dt_str}{players_info}")

# -----------------------------
# TABS PRINCIPALI
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📅 Prossime Partite NBA",
    "🔍 Confronto Dettagliato 2 Squadre",
    "📈 Verifica Tip Passati",
    "⛹️ Statistiche & Prop Giocatori"
])

teams_list = sorted(df_games["homeTeam"].unique().tolist())

# =============================
# TAB 1: PROSSIME PARTITE NBA
# =============================
with tab1:
    st.subheader("📅 Simulatore Turno / Prossime Partite NBA")
    st.caption("Seleziona gli incontri in programma (o usa l'ultima giornata disponibile) per ottenere subito probabilità 1/2, Totale Punti atteso e Top Tip.")

    c_set1, c_set2, c_set3 = st.columns([1, 1, 1])
    with c_set1:
        n_hist = st.slider("Finestra forma squadra (ultime N partite)", 10, 50, 25, key="t1_nhist")
    with c_set2:
        min_prob_t1 = st.slider("Probabilità minima Tip consigliato (%)", 50, 85, 62, key="t1_minp")
    with c_set3:
        num_matches = st.number_input("Numero partite da analizzare", min_value=1, max_value=15, value=5, step=1)

    last_date = df_games["dt"].max().date()
    sample_day = df_games[df_games["dt"].dt.date == last_date].head(int(num_matches))

    match_inputs = []
    for i in range(int(num_matches)):
        def_h = sample_day.iloc[i]["homeTeam"] if i < len(sample_day) else teams_list[i % len(teams_list)]
        def_a = sample_day.iloc[i]["awayTeam"] if i < len(sample_day) else teams_list[(i + 1) % len(teams_list)]
        col_a, col_b = st.columns(2)
        with col_a:
            h_sel = st.selectbox(f"Casa #{i+1}", teams_list, index=teams_list.index(def_h), key=f"t1_h_{i}")
        with col_b:
            a_sel = st.selectbox(f"Trasferta #{i+1}", teams_list, index=teams_list.index(def_a), key=f"t1_a_{i}")
        if h_sel != a_sel:
            match_inputs.append((h_sel, a_sel))

    if match_inputs:
        rows_out = []
        for h_t, a_t in match_inputs:
            res = predict_matchup(df_games, h_t, a_t, n_recent=n_hist)
            if res is None:
                continue
            best_tip = res["tips"][0]
            rows_out.append({
                "Match": f"{h_t} vs {a_t}",
                "1 (Casa) %": round(res["p_home"] * 100, 1),
                "2 (Ospite) %": round(res["p_away"] * 100, 1),
                "Punti Attesi": f"{res['exp_home']:.1f} - {res['exp_away']:.1f}",
                "Totale Atteso": round(res["exp_total"], 1),
                "Tip Principale": best_tip["Pick"],
                "Prob. Tip %": round(best_tip["Prob"] * 100, 1),
                "Quota Equa": round(1.0 / max(best_tip["Prob"], 0.01), 2),
                "Semaforo": "🟢" if best_tip["Prob"] * 100 >= min_prob_t1 else "🟡"
            })
        if rows_out:
            st.markdown("---")
            st.dataframe(pd.DataFrame(rows_out), use_container_width=True, hide_index=True)

# =============================
# TAB 2: CONFRONTO DETTAGLIATO 2 SQUADRE
# =============================
with tab2:
    st.subheader("🔍 Confronto Dettagliato 2 Squadre")
    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        home_sel = st.selectbox("Squadra di Casa", teams_list, index=0, key="t2_home")
    with col2:
        away_idx = 1 if len(teams_list) > 1 else 0
        away_sel = st.selectbox("Squadra in Trasferta", teams_list, index=away_idx, key="t2_away")
    with col3:
        n_form = st.slider("Ultime N gare", 10, 50, 25, key="t2_nform")

    if home_sel == away_sel:
        st.warning("Seleziona due squadre diverse.")
    else:
        pred = predict_matchup(df_games, home_sel, away_sel, n_recent=n_form)
        if pred is None:
            st.warning("Dati storici insufficienti per una delle due squadre.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"Vittoria {home_sel} (1)", f"{pred['p_home']*100:.1f}%", f"Quota equa {1/max(pred['p_home'],0.01):.2f}")
            m2.metric(f"Vittoria {away_sel} (2)", f"{pred['p_away']*100:.1f}%", f"Quota equa {1/max(pred['p_away'],0.01):.2f}")
            m3.metric("Punteggio Atteso", f"{pred['exp_home']:.1f} - {pred['exp_away']:.1f}", f"Diff {pred['exp_diff']:+.1f}")
            m4.metric("Totale Punti Atteso", f"{pred['exp_total']:.1f} pt")

            st.markdown("---")
            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("**🎯 Migliori Giocate Consigliate**")
                df_tips = pd.DataFrame([
                    {
                        "Giocata": t["Pick"],
                        "Probabilità": f"{t['Prob']*100:.1f}%",
                        "Quota Equa": f"{1/max(t['Prob'],0.01):.2f}"
                    }
                    for t in pred["tips"][:6]
                ])
                st.dataframe(df_tips, use_container_width=True, hide_index=True)

            with c_right:
                st.markdown("**📊 Linee Over / Under Punti Totali**")
                df_ou = pd.DataFrame([
                    {
                        "Linea": f"{line:.1f}",
                        "Over %": f"{vals['Over']*100:.1f}%",
                        "Under %": f"{vals['Under']*100:.1f}%",
                        "Quota Equa Over": f"{1/max(vals['Over'],0.01):.2f}",
                        "Quota Equa Under": f"{1/max(vals['Under'],0.01):.2f}",
                    }
                    for line, vals in pred["ou_probs"].items()
                ])
                st.dataframe(df_ou, use_container_width=True, hide_index=True)

            h2h = df_games[
                ((df_games["homeTeam"] == home_sel) & (df_games["awayTeam"] == away_sel)) |
                ((df_games["homeTeam"] == away_sel) & (df_games["awayTeam"] == home_sel))
            ].tail(8).sort_values("dt", ascending=False)

            if not h2h.empty:
                st.markdown("**🤝 Ultimi Scontri Diretti**")
                h2h_disp = h2h[["gameDate", "homeTeam", "awayTeam", "homeScore", "awayScore", "totalPoints"]].copy()
                h2h_disp.columns = ["Data", "Casa", "Ospite", "Pt Casa", "Pt Ospite", "Totale"]
                st.dataframe(h2h_disp, use_container_width=True, hide_index=True)

# =============================
# TAB 3: VERIFICA TIP PASSATI (POINT-IN-TIME) & SCHEDINA
# =============================
with tab3:
    st.subheader("📈 Verifica Storica dei Tip Suggeriti")
    st.caption("Calcolo point-in-time: per ogni partita già conclusa il modello usa solo i dati disponibili fino a quel momento.")

    seasons = sorted(df_games["season"].unique().tolist(), reverse=True)
    col_s1, col_s2 = st.columns([2, 2])
    with col_s1:
        sel_season = st.selectbox("Seleziona stagione da verificare", seasons, index=0)
    with col_s2:
        n_eval = st.slider("Ultime partite analizzate", 20, 200, 80, step=10)

    df_season = df_games[df_games["season"] == sel_season].tail(n_eval).copy()

    eval_records = []
    for _, row in df_season.iterrows():
        past_df = df_games[df_games["dt"] < row["dt"]]
        res = predict_matchup(past_df, row["homeTeam"], row["awayTeam"], n_recent=25)
        if res is None:
            continue
        for tip in res["tips"][:3]:
            hit = evaluate_tip_outcome(tip, row["homeScore"], row["awayScore"])
            brier = (tip["Prob"] - hit) ** 2
            eval_records.append({
                "Data": row["gameDate"],
                "Match": f"{row['homeTeam']} vs {row['awayTeam']}",
                "Risultato": f"{int(row['homeScore'])}-{int(row['awayScore'])} ({int(row['totalPoints'])})",
                "Tip": tip["Pick"],
                "Prob": tip["Prob"],
                "QuotaEqua": round(1.0 / max(tip["Prob"], 0.01), 2),
                "Preso": hit,
                "Brier": brier
            })

    df_eval = pd.DataFrame(eval_records)

    st.markdown("---")
    st.subheader("🎟️ Schedina del Giorno & 📋 Tip Passati")

    left_sched, right_stats = st.columns([1.15, 1])

    with right_stats:
        st.markdown(f"### 📋 Tip Passati ({sel_season})")
        if not df_eval.empty:
            tot_val = len(df_eval)
            tot_presi = int(df_eval["Preso"].sum())
            win_rate = (tot_presi / tot_val) * 100.0
            brier_avg = float(df_eval["Brier"].mean())
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Valutati", f"{tot_val}")
            k2.metric("Presi", f"{tot_presi}")
            k3.metric("Successo", f"{win_rate:.1f}%")
            k4.metric("Brier", f"{brier_avg:.3f}")
        else:
            st.info("Dati insufficienti per il backtest.")

    with left_sched:
        st.markdown("### 🎟️ Schedina del Giorno")
        if not df_eval.empty:
            avail_dates = sorted(df_eval["Data"].unique().tolist(), reverse=True)
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                sel_day = st.selectbox("Giorno schedina", avail_dates, index=0)
            with sc2:
                max_ev = st.selectbox("Max eventi", [2, 3, 4, 5, 6], index=2)
            with sc3:
                puntata = st.number_input("Puntata (€)", min_value=1.0, max_value=1000.0, value=10.0, step=1.0)

            min_p_sched = st.slider("Probabilità minima singola giocata (%)", 50, 85, 65)

            day_picks = (
                df_eval[(df_eval["Data"] == sel_day) & (df_eval["Prob"] * 100 >= min_p_sched)]
                .sort_values("Prob", ascending=False)
                .drop_duplicates(subset=["Match"])
                .head(max_ev)
            )

            if not day_picks.empty:
                quota_tot = float(np.prod(day_picks["QuotaEqua"].values))
                vincita_pot = puntata * quota_tot
                presa_tot = bool(day_picks["Preso"].all())
                st.write(f"**Quota totale (equa):** `{quota_tot:.2f}` | **Vincita potenziale:** `€ {vincita_pot:.2f}` | **Esito schedina:** {'✅ PRESA' if presa_tot else '❌ PERSA'}")
                disp_s = day_picks[["Match", "Tip", "Prob", "QuotaEqua", "Risultato", "Preso"]].copy()
                disp_s["Prob"] = (disp_s["Prob"] * 100).round(1).astype(str) + "%"
                disp_s["Esito"] = disp_s["Preso"].map({1: "✅", 0: "❌"})
                st.dataframe(disp_s[["Match", "Tip", "Prob", "QuotaEqua", "Risultato", "Esito"]], use_container_width=True, hide_index=True)
            else:
                st.info("Nessun evento supera la soglia di probabilità selezionata in questa data.")

    if not df_eval.empty:
        st.markdown("---")
        st.markdown("**Dettaglio Ultime Valutazioni**")
        disp_all = df_eval.tail(30).iloc[::-1].copy()
        disp_all["Prob %"] = (disp_all["Prob"] * 100).round(1)
        disp_all["Esito"] = disp_all["Preso"].map({1: "✅ Preso", 0: "❌ Perso"})
        st.dataframe(
            disp_all[["Data", "Match", "Tip", "Prob %", "QuotaEqua", "Risultato", "Esito"]],
            use_container_width=True,
            hide_index=True
        )

# =============================
# TAB 4: STATISTICHE & PROP GIOCATORI
# =============================
with tab4:
    st.subheader("⛹️ Analisi & Prop Giocatori NBA")
    if df_players.empty:
        st.warning("File `nba_players.csv` non trovato nella repository.")
    else:
        cutoff_recent = df_players["dt"].max() - timedelta(days=365)
        recent_players = sorted(df_players[df_players["dt"] >= cutoff_recent]["playerName"].dropna().unique().tolist())
        if not recent_players:
            recent_players = sorted(df_players["playerName"].dropna().unique().tolist())

        stat_map = {
            "Punti (PTS)": ("points", 1.0),
            "Rimbalzi Totali (REB)": ("reboundsTotal", 1.0),
            "Assist (AST)": ("assists", 0.5),
            "Triple Segnate (3PM)": ("threePointersMade", 0.5),
            "Tiri da 2 Segnati (2PM)": ("twoPointersMade", 0.5),
            "Punti + Rimbalzi + Assist (PRA)": ("PRA", 1.5),
            "Punti + Rimbalzi (PR)": ("PR", 1.5),
            "Punti + Assist (PA)": ("PA", 1.5),
            "Rimbalzi + Assist (RA)": ("RA", 1.0),
            "Tiri da 2 Tentati (2PA)": ("twoPointersAttempted", 1.0),
            "Triple Tentate (3PA)": ("threePointersAttempted", 1.0),
            "Tiri dal Campo Segnati (FGM)": ("fieldGoalsMade", 1.0),
            "Tiri Liberi Segnati (FTM)": ("freeThrowsMade", 0.5),
            "Palle Rubate (STL)": ("steals", 0.5),
            "Stoppate (BLK)": ("blocks", 0.5),
            "Palle Perse (TOV)": ("turnovers", 0.5),
        }

        sub_p1, sub_p2 = st.tabs([
            "🎯 Consigli Giocatori per Match (Tutte le Voci)",
            "📊 Dettaglio Singolo Giocatore & Tutte le Statistiche"
        ])

        with sub_p1:
            st.caption("Trova le prop consigliate (inclusi **Over Punti**) sulle squadre di un match con soglia predefinita al **50%**.")
            mc1, mc2, mc3, mc4 = st.columns([2, 2, 1, 1])
            with mc1:
                pm_home = st.selectbox("Squadra Casa", teams_list, index=0, key="pm_h")
            with mc2:
                pm_away = st.selectbox("Squadra Trasferta", teams_list, index=1 if len(teams_list) > 1 else 0, key="pm_a")
            with mc3:
                pm_n = st.selectbox("Ultime gare", [10, 15, 20, 30], index=1, key="pm_n")
            with mc4:
                pm_min_prob = st.slider("Soglia min. %", 45, 75, 50, step=5, key="pm_prob")

            pm_f1, pm_f2 = st.columns([1.5, 2.5])
            with pm_f1:
                pm_min_min = st.slider("Minuti medi minimi", 10, 32, 18, step=2, key="pm_min")
            with pm_f2:
                pm_mercati = st.multiselect(
                    "Mercati inclusi",
                    ["Punti", "Rimbalzi", "Assist", "Triple (3PM)", "Tiri da 2 (2PM)", "P+R+A (PRA)"],
                    default=["Punti", "Rimbalzi", "Assist", "Triple (3PM)", "Tiri da 2 (2PM)", "P+R+A (PRA)"],
                    key="pm_mercati"
                )

            if pm_home == pm_away:
                st.warning("Seleziona due squadre diverse.")
            else:
                df_props_match = genera_consigli_giocatori_match(
                    df_players,
                    pm_home,
                    pm_away,
                    n_ultime=pm_n,
                    min_minuti=float(pm_min_min),
                    min_prob=float(pm_min_prob),
                    min_hit=float(pm_min_prob)
                )
                if not df_props_match.empty and pm_mercati:
                    df_props_match = df_props_match[df_props_match["Mercato"].isin(pm_mercati)].copy()

                if not df_props_match.empty:
                    c_pts_cnt = int((df_props_match["Mercato"] == "Punti").sum())
                    st.success(f"Trovate **{len(df_props_match)}** prop >= {pm_min_prob}% (di cui **{c_pts_cnt}** Over Punti).")
                    st.dataframe(df_props_match, use_container_width=True, hide_index=True)
                else:
                    st.info("Nessuna prop supera i filtri impostati. Prova ad abbassare la soglia % o i minuti medi.")

        with sub_p2:
            p_col1, p_col2, p_col3, p_col4 = st.columns([2, 2, 1.2, 1.2])
            with p_col1:
                sel_player = st.selectbox("Seleziona Giocatore", recent_players, index=0)
            with p_col2:
                sel_stat_lbl = st.selectbox("Voce Statistica Principale", list(stat_map.keys()), index=0)
            with p_col3:
                last_n_games = st.selectbox("Campione gare", [5, 10, 15, 20, 30, 50], index=2)
            with p_col4:
                split_loc = st.selectbox("Campo", ["Tutte", "Casa", "Trasferta"], index=0)

            stat_col, margin_def = stat_map[sel_stat_lbl]
            p_df = df_players[df_players["playerName"] == sel_player].copy()
            if split_loc == "Casa":
                p_df = p_df[p_df["home"] == 1]
            elif split_loc == "Trasferta":
                p_df = p_df[p_df["home"] == 0]

            p_sub = p_df.tail(last_n_games).copy()

            if p_sub.empty:
                st.info("Nessuna partita disponibile con i filtri selezionati.")
            else:
                vals = p_sub[stat_col].astype(float).values
                mean_v = float(np.mean(vals))
                med_v = float(np.median(vals))
                std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 1.0
                min_v = float(np.min(vals))
                max_v = float(np.max(vals))
                avg_min = float(p_sub["numMinutes"].mean())

                default_line = max(0.5, np.floor(min(mean_v - margin_def, med_v)) + 0.5)
                line_val = st.number_input(
                    f"Linea Over/Under per {sel_stat_lbl}",
                    min_value=0.5,
                    max_value=100.0,
                    value=float(default_line),
                    step=0.5
                )

                emp_over = float(np.mean(vals > line_val))
                emp_under = 1.0 - emp_over
                mod_over = 1.0 - norm_cdf(line_val, mean_v, max(std_v, 0.8))
                blend_over = 0.65 * emp_over + 0.35 * mod_over
                blend_under = 1.0 - blend_over

                pm1, pm2, pm3, pm4, pm5 = st.columns(5)
                pm1.metric("Media / Mediana", f"{mean_v:.1f} / {med_v:.1f}", f"Min-Max: {int(min_v)}-{int(max_v)}")
                pm2.metric("Minuti Medi", f"{avg_min:.1f} min")
                pm3.metric(f"Hit Rate Storico Over {line_val}", f"{emp_over*100:.1f}%", f"{int(np.sum(vals > line_val))}/{len(vals)} gare")
                pm4.metric(f"Prob. Stimata Over {line_val}", f"{blend_over*100:.1f}%", f"Quota equa {1/max(blend_over,0.01):.2f}")
                pm5.metric(f"Prob. Stimata Under {line_val}", f"{blend_under*100:.1f}%", f"Quota equa {1/max(blend_under,0.01):.2f}")

                st.markdown("**📋 Riepilogo Tutte le Voci del Giocatore (Soglia 50%)**")
                all_player_rows = []
                for lbl_m, (col_m, marg_m) in stat_map.items():
                    if col_m not in p_sub.columns:
                        continue
                    v_m = p_sub[col_m].astype(float).values
                    info_m = calc_player_prop_for_stat(v_m, lbl_m, marg_m)
                    if info_m is not None:
                        all_player_rows.append({
                            "Mercato": lbl_m,
                            "Giocata Suggerita": info_m["Giocata"],
                            "Media": info_m["Media"],
                            "Mediana": info_m["Mediana"],
                            "Hit Rate %": info_m["Hit Rate %"],
                            "Prob. Stimata %": info_m["Prob. Stimata %"],
                            "Quota Equa": info_m["Quota Equa"],
                            ">= 50%": "✅" if info_m["Prob. Stimata %"] >= 50.0 else "❌"
                        })
                if all_player_rows:
                    st.dataframe(pd.DataFrame(all_player_rows), use_container_width=True, hide_index=True)

                st.markdown("---")
                st.markdown(f"**📋 Ultime {len(p_sub)} Partite di {sel_player}**")
                log_cols = [
                    "gameDate", "playerteamName", "opponentteamName", "home", "numMinutes",
                    "points", "reboundsTotal", "assists", "twoPointersMade", "threePointersMade", "PRA"
                ]
                log_disp = p_sub[log_cols].iloc[::-1].copy()
                log_disp["home"] = log_disp["home"].map({1: "Casa", 0: "Trasf."})
                log_disp["Esito Linea"] = np.where(log_disp[stat_col] > line_val, f"✅ Over {line_val}", f"❌ Under {line_val}")
                log_disp.columns = [
                    "Data", "Squadra", "Avversario", "Dove", "Min",
                    "PTS", "REB", "AST", "2PM", "3PM", "PRA", "Esito Linea"
                ]
                st.dataframe(log_disp, use_container_width=True, hide_index=True)

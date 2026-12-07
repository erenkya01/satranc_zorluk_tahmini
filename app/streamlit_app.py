import base64
import random
from contextlib import closing
import sqlite3
import sys
from pathlib import Path

import chess
import chess.svg
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if not (ROOT_DIR / "src" / "inference.py").is_file():
    ROOT_DIR = ROOT_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.inference import PIECE_NAMES_TR, PuzzleDifficultyPredictor

DB_PATH = ROOT_DIR / "data" / "puzzles.db"

st.set_page_config(
    page_title="Satranç Bulmacası Zorluk Tahmini",
    page_icon="♟️",
    layout="wide",
)


@st.cache_resource
def get_predictor(model_dir_str: str):
    return PuzzleDifficultyPredictor(model_dir=model_dir_str)


@st.cache_data(ttl=600, max_entries=8, show_spinner=False)
def matching_test_ids(min_rating: int, max_rating: int, db_mtime: int):
    with closing(sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)) as conn:
        return [row[0] for row in conn.execute(
            "SELECT puzzle_id FROM raw_puzzles WHERE split = 'test' AND rating BETWEEN ? AND ?",
            (min_rating, max_rating),
        )]


def fetch_random_test_puzzle(min_rating: int, max_rating: int):
    ids = matching_test_ids(min_rating, max_rating, DB_PATH.stat().st_mtime_ns)
    return fetch_puzzle_by_id(random.choice(ids)) if ids else None


def fetch_puzzle_by_id(puzzle_id: str):
    conn = sqlite3.connect(DB_PATH.as_uri() + "?mode=ro", uri=True)
    row = conn.execute(
        """
        SELECT puzzle_id, fen, moves, rating, themes
        FROM raw_puzzles
        WHERE puzzle_id = ?
        LIMIT 1
        """,
        (puzzle_id.strip(),),
    ).fetchone()
    conn.close()
    return row


def render_svg_board(fen: str, last_move: chess.Move | None, orientation_white: bool):
    board = chess.Board(fen)
    orientation = chess.WHITE if orientation_white else chess.BLACK
    svg_code = chess.svg.board(
        board=board,
        lastmove=last_move,
        orientation=orientation,
        size=430,
    )
    b64 = base64.b64encode(svg_code.encode("utf-8")).decode("utf-8")
    st.markdown(
        f'<div style="display:flex; justify-content:center;"><img src="data:image/svg+xml;base64,{b64}"/></div>',
        unsafe_allow_html=True,
    )


def difficulty_tier(rating: int) -> str:
    if rating < 1100:
        return "Başlangıç (Novice)"
    if rating < 1500:
        return "Orta (Intermediate)"
    if rating < 1900:
        return "İleri (Advanced)"
    if rating < 2300:
        return "Usta Adayı (Expert)"
    return "Usta Seviyesi (Master)"


def main():
    st.title("♟️ Satranç Bulmacalarının Zorluk Derecesi Tahmin Sistemi")
    st.caption(
        "Sivas Cumhuriyet Üniversitesi Bilgisayar Mühendisliği Bitirme Projesi | "
        "Çok Adımlı Maia-2 (Rapid & Blitz) Hamle Politikası + 107 Öznitelikli Hibrit GBDT + Artık Öğrenme"
    )

    with st.sidebar:
        st.header("Model Mimarisi Seçimi")
        model_options = {}
        if (ROOT_DIR / "models_v4").exists():
            model_options["v4: Çok Adımlı Hamle Politikası (107 Özellik | Blitz/Rapid + Ply 1/3/5)"] = str(
                ROOT_DIR / "models_v4"
            )
        if (ROOT_DIR / "models_v3_1").exists():
            model_options["v3.1: Stabilize Hibrit (84 Özellik + RD Ağırlıklı | 241.1 RMSE)"] = str(
                ROOT_DIR / "models_v3_1"
            )
        if (ROOT_DIR / "models_v3_full").exists():
            model_options["v3: Tam Hibrit (84 Özellik + Ply 1&3 Maia-2 | 241.4 RMSE)"] = str(
                ROOT_DIR / "models_v3_full"
            )
        if (ROOT_DIR / "models_hybrid_maia2").exists():
            model_options["v2: Hibrit (70 Özellik + Ply 1 Maia-2 | 261.7 RMSE)"] = str(
                ROOT_DIR / "models_hybrid_maia2"
            )
        if (ROOT_DIR / "models_structural_only").exists():
            model_options["v1: Saf Yapısal (56 Özellik | 282.7 RMSE)"] = str(
                ROOT_DIR / "models_structural_only"
            )

        if not model_options:
            st.error("Eğitilmiş model klasörü bulunamadı!")
            return

        selected_model_label = st.selectbox(
            "Aktif Tahmin Modeli:",
            list(model_options.keys()),
        )
        predictor = get_predictor(model_options[selected_model_label])

        use_calibration = None
        if predictor.is_v4:
            use_calibration = st.checkbox("Deneysel B-Spline kalibrasyonu", value=False)
            st.caption("Varsayılan: residual nokta tahmini (Val RMSE 231,367).")

        st.divider()
        st.header("Veri Kaynağı Seçimi")
        mode = st.radio(
            "Çalışma Modu:",
            [
                "Test Kümesinden Bulmaca Çek",
                "Bulmaca ID ile Sorgula",
                "Özel Pozisyon Gir (FEN + PGN/UCI)",
            ],
        )

        st.divider()
        actual_rating = None
        puzzle_id = None
        themes = ""

        if mode == "Test Kümesinden Bulmaca Çek":
            tier_preset = st.selectbox(
                "Hızlı Zorluk Filtresi:",
                [
                    "Tümü (1000 – 2200)",
                    "Başlangıç (< 1100)",
                    "Orta (1100 – 1500)",
                    "İleri (1500 – 1900)",
                    "Usta Adayı (1900 – 2300)",
                    "Usta Seviyesi (2300+)",
                    "Özel Aralık",
                ],
            )
            preset_bounds = {
                "Tümü (1000 – 2200)": (1000, 2200),
                "Başlangıç (< 1100)": (600, 1099),
                "Orta (1100 – 1500)": (1100, 1499),
                "İleri (1500 – 1900)": (1500, 1899),
                "Usta Adayı (1900 – 2300)": (1900, 2299),
                "Usta Seviyesi (2300+)": (2300, 2900),
            }
            if tier_preset == "Özel Aralık":
                rating_range = st.slider(
                    "Hedef Zorluk Aralığı (Glicko-2):", 600, 2900, (1000, 2200), step=100
                )
            else:
                rating_range = preset_bounds[tier_preset]

            refresh = st.button("🎲 Yeni Test Bulmacası Getir", use_container_width=True)
            if not DB_PATH.exists():
                st.error("data/puzzles.db bulunamadı!")
                return
            sample_key = (tuple(rating_range), DB_PATH.stat().st_mtime_ns)
            if refresh or st.session_state.get("sample_key") != sample_key:
                st.session_state["sample_puzzle"] = fetch_random_test_puzzle(*rating_range)
                st.session_state["sample_key"] = sample_key

            sample = st.session_state.get("sample_puzzle")
            if sample:
                puzzle_id, fen_input, moves_input, actual_rating, themes = sample
                st.info(
                    f"**Bulmaca ID:** `{puzzle_id}`\n\n"
                    f"**Gerçek Lichess Puanı:** `{actual_rating}` ({difficulty_tier(actual_rating)})"
                )
            else:
                st.warning("Seçilen kaynakta bulmaca yok. Başka bir aralık veya ID deneyin.")
                return

        elif mode == "Bulmaca ID ile Sorgula":
            query_id = st.text_input("Lichess Bulmaca ID:", value="00Kmw")
            row = fetch_puzzle_by_id(query_id) if DB_PATH.exists() else None
            if row:
                puzzle_id, fen_input, moves_input, actual_rating, themes = row
                st.info(
                    f"**Bulmaca ID:** `{puzzle_id}`\n\n"
                    f"**Gerçek Lichess Puanı:** `{actual_rating}` ({difficulty_tier(actual_rating)})"
                )
            else:
                st.warning("Bu ID veritabanında bulunamadı.")
                st.warning("Seçilen kaynakta bulmaca yok. Başka bir aralık veya ID deneyin.")
                return
        else:
            st.markdown("Dışarıdan herhangi bir FEN ve çözüm hamlelerini (UCI veya PGN) yapıştırın:")
            fen_input = st.text_input(
                "FEN Pozisyonu:",
                value="rnbqkbnr/pppp1ppp/8/4p3/8/5P2/PPPPP1PP/RNBQKBNR w KQkq - 0 2",
            )
            moves_input = st.text_area(
                "Hamle Dizisi (1. hamle rakip hatası, devamı çözüm):",
                value="g2g4 d8h4",
                height=90,
            )

        st.divider()
        st.caption(f"Aktif Dizin: `{predictor.model_dir.name}`")

    try:
        prediction_key = (str(predictor.model_dir), use_calibration, puzzle_id, fen_input, moves_input)
        if st.session_state.get("prediction_key") != prediction_key:
            with st.spinner("Zorluk tahmini hesaplanıyor..."):
                result = predictor.predict(fen_input, moves_input, puzzle_id=puzzle_id,
                                           use_calibration=use_calibration)
            st.session_state["prediction_result"] = result
            st.session_state["prediction_key"] = prediction_key
        result = st.session_state["prediction_result"]
    except Exception as exc:
        st.error(f"Pozisyon veya hamle dizisi çözümlenemedi: {exc}")
        return

    pred_rating = result["predicted_rating"]
    risk_score = result["uncertainty_score"]
    states = result["states"]
    feats = result["features"]

    # Üst Metrik Kartları
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    col_m1.metric("Tahmini Glicko-2 Zorluğu", f"{pred_rating} Elo")
    col_m2.metric("Belirsizlik skoru", str(risk_score) if risk_score is not None else "—")
    if risk_score is None:
        st.caption("Residual tahmini için belirsizlik skoru ayrıca doğrulanmadığından gösterilmiyor.")
    else:
        st.caption("Belirsizlik skoru bir hata riski göstergesidir; güven düzeyi veya istatistiksel tahmin aralığı değildir.")
    col_m3.metric("Tahmini Zorluk Sınıfı", difficulty_tier(pred_rating))

    if actual_rating is not None:
        diff = pred_rating - actual_rating
        col_m4.metric(
            f"Gerçek Sınıf ({difficulty_tier(actual_rating).split()[0]})",
            f"{actual_rating} Elo",
            delta=f"Fark: {diff:+d} Elo",
        )
    else:
        col_m4.metric("Çözüm Derinliği", f"{feats['solver_moves_count']} Hamle ({feats['solution_ply']} ply)")

    st.divider()

    left_col, right_col = st.columns([1.05, 1.15])

    with left_col:
        st.subheader(f"Hamle Gezinme Tahtası ({result['solver_color']} Oynar)")
        step_idx = st.slider(
            "Hamle Adımı (0: Ham FEN, 1: Rakip Hatası Sonrası Başlangıç, 2+: Çözüm):",
            min_value=0,
            max_value=len(states) - 1,
            value=1,
            format="Adım %d",
            key=f"board_step_{puzzle_id or fen_input}_{moves_input}",
        )
        current_state = states[step_idx]
        st.markdown(f"**Mevcut Konum:** `{current_state['label']}`")
        render_svg_board(
            fen=current_state["fen"],
            last_move=current_state["last_move"],
            orientation_white=(result["solver_color"] == "Beyaz"),
        )
        if themes:
            st.caption(f"**Lichess Temaları:** `{themes}`")

    with right_col:
        st.subheader("Çok Aşamalı Model Çıktıları")
        model_df = pd.DataFrame(
            list(result["models"].items()), columns=["Model / Aşama", "Puan / Katkı"]
        )
        st.dataframe(model_df, use_container_width=True, hide_index=True)

        if result["is_hybrid"] and "maia_prob_1500" in feats:
            st.subheader("Maia-2 Hamle Politikası Analizi")
            maia_rows = [
                (
                    "1. Hamle (Ply 1) Model Olasılığı (1500 Elo)",
                    f"%{feats['maia_prob_1500'] * 100:.1f} (Sıra: {int(feats['maia_move_rank_1500'])})",
                ),
                (
                    "1. Hamle (Ply 1) Model Olasılığı (1900 Elo)",
                    f"%{feats['maia_prob_1900'] * 100:.1f}",
                ),
            ]

            if result.get("is_v3") and feats.get("has_ply3", 0.0) >= 0.5:
                maia_rows.extend(
                    [
                        (
                            "2. Hamle (Ply 3) Model Olasılığı (1500 Elo)",
                            f"%{feats['maia_p3_prob_1500'] * 100:.1f} (Sıra: {int(feats['maia_p3_rank_1500'])})",
                        ),
                        (
                            "Koşullu Hamle Olasılıkları Çarpımı (Ply 1 × Ply 3)",
                            f"%{feats['maia_chain_prob_1500'] * 100:.1f}",
                        ),
                    ]
                )

            if result.get("is_v4"):
                maia_rows.extend(
                    [
                        (
                            "Rapid − Blitz Politika Farkı (1900 Elo)",
                            f"{feats['maia_rapid_minus_blitz_1900'] * 100:+.1f} puan",
                        ),
                        (
                            "Blitz Tuzak Sapması (Top-1 − Çözüm)",
                            f"%{feats['maia_blitz_trap_gap_1900'] * 100:.1f}",
                        ),
                        (
                            "Rakip Savunma Dallanma Entropisi (Ply 2)",
                            f"{feats['opp_p2_entropy_1900']:.2f} nat",
                        ),
                    ]
                )
                if feats.get("has_ply5", 0.0) >= 0.5:
                    maia_rows.append(
                        (
                            "3. Hamle (Ply 5) Model Olasılığı (1900 Elo)",
                            f"%{feats['maia_p5_prob_1900'] * 100:.1f} (Sıra: {int(feats['maia_p5_rank_1900'])})",
                        )
                    )

            maia_rows.extend(
                [
                    ("Yetenek Ayrım Eğimi (1900 − 1100)", f"{feats['maia_prob_slope'] * 100:+.1f} puan"),
                    ("Karar Belirsizliği Entropisi (1500 Elo)", f"{feats['maia_entropy_1500']:.2f} nat"),
                ]
            )
            st.caption("Olasılıklar Maia-2 model çıktılarıdır; ölçülmüş insan çözüm başarı oranları değildir.")
            maia_df = pd.DataFrame(maia_rows, columns=["Maia-2 Öznitelik", "Değer"])
            st.dataframe(maia_df, use_container_width=True, hide_index=True)

        st.subheader("Yapısal Öznitelikler")
        piece_name = PIECE_NAMES_TR.get(feats["first_move_piece"], "-")
        drivers = [
            ("Başlangıç Yasal Hamle Sayısı (Dallanma)", f"{feats['legal_moves_start']} hamle"),
            ("Çözüm Uzunluğu", f"{feats['solver_moves_count']} çözücü hamlesi ({feats['solution_ply']} ply)"),
            (
                "İlk Hamle Karakteri",
                "Sessiz Hamle (Quiet)"
                if feats["first_move_is_quiet"]
                else ("Şah Çekiş" if feats["first_move_is_check"] else "Taş Alma"),
            ),
            ("İlk Hamle Taşı ve Mesafesi", f"{piece_name} ({feats['first_move_dist']} kare Manhattan)"),
            ("Taş Fedası (Sacrifice)", "Evet" if feats["is_sacrifice"] else "Hayır"),
            ("Mat ile Bitiş", "Evet" if feats["ends_in_mate"] else "Hayır"),
            ("Net Materyal Kazancı", f"{feats['material_gain']:+.0f} puan"),
            ("Rakip Şah Çevresi Baskısı", f"{feats['opp_king_attackers']} saldırı birimi"),
        ]
        drivers_df = pd.DataFrame(drivers, columns=["Yapısal Öznitelik", "Değer"])
        st.dataframe(drivers_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
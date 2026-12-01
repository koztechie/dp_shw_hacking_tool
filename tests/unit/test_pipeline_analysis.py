"""Тести аналітичного конвеєра (етап 12 PLAN_64).

`pipeline._run_analysis_pipeline` — ядро, яке збирає правила, профіль,
ідеї та записує прогноз у БД. Покриття до етапу: 21.5%.
Важкі листи (ШІ, мережа, кеш, Sentence-BERT) замокані — перевіряємо
структуру потоку: кешування, фолбеки, падінінг до 3 ідей, транзакцію.
"""
from unittest.mock import MagicMock, patch

from src.analyzer.pipeline import (
    _run_analysis_pipeline,
    analyze_hackathon,
    analyze_hackathon_offline,
)

HTML = "<html><head><meta property='og:image' content='https://cdn/b.png'/></head><body><h1>H</h1></body></html>"


def _data(**overrides):
    data = {
        "title": "Hack",
        "url": "https://x.devpost.com",
        "rules_url": "https://x.devpost.com/rules",
        "organizer": "",
        "banner_url": None,
        "invite_only": False,
        "students_only": False,
    }
    data.update(overrides)
    return data


def _ideas(n=3):
    return [{"title": f"Idea {i}", "solution": "s", "win_probability": 0.5} for i in range(n)]


@patch("src.analyzer.pipeline.rank_ideas")
@patch("src.analyzer.pipeline.generate_winning_ideas")
@patch("src.analyzer.pipeline.analyze_hackathon_profile")
@patch("src.analyzer.pipeline.set_cache")
@patch("src.analyzer.pipeline.get_cached", return_value=None)
@patch("src.analyzer.pipeline.extract_hard_constraints_with_ai")
@patch("src.analyzer.pipeline.fetch_and_clean_rules")
@patch("src.analyzer.pipeline.get_connection")
def test_pipeline_happy_path_saves_prediction(
    mock_conn, mock_rules, mock_constraints, mock_get_cached, mock_set_cache,
    mock_profile, mock_ideas, mock_rank,
):
    """Повний прохід: правила -> профіль -> ідеї -> 3 ідеї -> запис у БД."""
    mock_rules.return_value = "rules text"
    mock_constraints.return_value = {"max_team": 4}
    mock_profile.return_value = {"summary": "profile"}
    mock_ideas.return_value = _ideas(5)
    mock_rank.return_value = _ideas(3)[::-1]  # вже відсортовані

    con = MagicMock()
    mock_conn.return_value = con

    result = _run_analysis_pipeline(_data(), "https://x.devpost.com")

    assert result["prediction_id"]
    assert result["constraints"] == {"max_team": 4}
    assert len(result["ideas"]) == 3
    con.execute.assert_any_call("BEGIN")
    assert any("INSERT INTO predictions" in str(c[0][0]) for c in con.execute.call_args_list if c[0])
    con.commit.assert_called_once()


@patch("src.analyzer.pipeline.rank_ideas")
@patch("src.analyzer.pipeline.generate_winning_ideas")
@patch("src.analyzer.pipeline.analyze_hackathon_profile")
@patch("src.analyzer.pipeline.set_cache")
@patch("src.analyzer.pipeline.get_cached", return_value=None)
@patch("src.analyzer.pipeline.extract_hard_constraints_with_ai")
@patch("src.analyzer.pipeline.fetch_and_clean_rules")
@patch("src.analyzer.pipeline.get_connection")
def test_pipeline_pads_to_three_ideas(
    mock_conn, mock_rules, mock_constraints, mock_get_cached, mock_set_cache,
    mock_profile, mock_ideas, mock_rank,
):
    """Якщо згенеровано 2 ідеї — UI завжди отримує 3 (одна порожня)."""
    mock_profile.return_value = {}
    mock_ideas.return_value = _ideas(2)
    mock_rank.return_value = _ideas(2)

    result = _run_analysis_pipeline(_data(), "https://x.devpost.com")

    assert len(result["ideas"]) == 3
    assert result["ideas"][-1]["title"] == ""


@patch("src.analyzer.pipeline.rank_ideas")
@patch("src.analyzer.pipeline.generate_winning_ideas")
@patch("src.analyzer.pipeline.analyze_hackathon_profile")
@patch("src.analyzer.pipeline.set_cache")
@patch("src.analyzer.pipeline.get_cached", return_value=None)
@patch("src.analyzer.pipeline.extract_hard_constraints_with_ai")
@patch("src.analyzer.pipeline.fetch_and_clean_rules")
@patch("src.analyzer.pipeline.get_connection")
def test_pipeline_skips_rules_when_no_url(
    mock_conn, mock_rules, mock_constraints, mock_get_cached, mock_set_cache,
    mock_profile, mock_ideas, mock_rank,
):
    """Без rules_url — мережа і ШІ-витяг правил не викликаються взагалі."""
    mock_profile.return_value = {}
    mock_ideas.return_value = _ideas(3)
    mock_rank.return_value = _ideas(3)

    _run_analysis_pipeline(_data(rules_url=""), "https://x.devpost.com")

    mock_rules.assert_not_called()
    mock_constraints.assert_not_called()


@patch("src.analyzer.pipeline.rank_ideas")
@patch("src.analyzer.pipeline.generate_winning_ideas")
@patch("src.analyzer.pipeline.analyze_hackathon_profile")
@patch("src.analyzer.pipeline.set_cache")
@patch("src.analyzer.pipeline.get_cached", return_value=None)
@patch("src.analyzer.pipeline.extract_hard_constraints_with_ai")
@patch("src.analyzer.pipeline.fetch_and_clean_rules")
@patch("src.analyzer.pipeline.get_connection")
@patch("src.scraper.http_client.safe_get")
def test_pipeline_downloads_small_banner_for_vision(
    mock_safe_get, mock_conn, mock_rules, mock_constraints, mock_get_cached,
    mock_set_cache, mock_profile, mock_ideas, mock_rank,
):
    """Банер <4 МБ завантажується і передається у ШІ-аналіз."""
    mock_safe_get.return_value = MagicMock(content=b"img" * 100)
    mock_profile.return_value = {}
    mock_ideas.return_value = _ideas(3)
    mock_rank.return_value = _ideas(3)

    _run_analysis_pipeline(_data(banner_url="https://cdn/b.png"), "https://x.devpost.com")

    mock_safe_get.assert_called_once()
    banner_bytes = mock_profile.call_args[0][2]
    assert banner_bytes == b"img" * 100


@patch("src.analyzer.pipeline.rank_ideas")
@patch("src.analyzer.pipeline.generate_winning_ideas")
@patch("src.analyzer.pipeline.analyze_hackathon_profile")
@patch("src.analyzer.pipeline.set_cache")
@patch("src.analyzer.pipeline.get_cached", return_value=None)
@patch("src.analyzer.pipeline.extract_hard_constraints_with_ai")
@patch("src.analyzer.pipeline.fetch_and_clean_rules")
@patch("src.analyzer.pipeline.get_connection")
@patch("src.scraper.http_client.safe_get")
def test_pipeline_skips_oversized_banner(
    mock_safe_get, mock_conn, mock_rules, mock_constraints, mock_get_cached,
    mock_set_cache, mock_profile, mock_ideas, mock_rank,
):
    """Банер ≥4 МБ відкидається (ліміт пам'яті), аналіз не падає."""
    mock_safe_get.return_value = MagicMock(content=b"x" * (4 * 1024 * 1024 + 1))
    mock_profile.return_value = {}
    mock_ideas.return_value = _ideas(3)
    mock_rank.return_value = _ideas(3)

    _run_analysis_pipeline(_data(banner_url="https://cdn/big.png"), "https://x.devpost.com")

    assert mock_profile.call_args[0][2] is None


@patch("src.analyzer.pipeline.rank_ideas")
@patch("src.analyzer.pipeline.generate_winning_ideas")
@patch("src.analyzer.pipeline.analyze_hackathon_profile")
@patch("src.analyzer.pipeline.set_cache")
@patch("src.analyzer.pipeline.get_cached", return_value=None)
@patch("src.analyzer.pipeline.extract_hard_constraints_with_ai")
@patch("src.analyzer.pipeline.fetch_and_clean_rules")
@patch("src.analyzer.pipeline.get_connection")
def test_pipeline_survives_db_failure(
    mock_conn, mock_rules, mock_constraints, mock_get_cached, mock_set_cache,
    mock_profile, mock_ideas, mock_rank,
):
    """Помилка запису в БД не валить аналіз: rollback і відповідь повертається."""
    con = MagicMock()

    def _execute(sql, *args, **kwargs):
        if "INSERT" in str(sql):
            raise Exception("db locked")
        return None

    con.execute.side_effect = _execute
    mock_conn.return_value = con
    mock_profile.return_value = {}
    mock_ideas.return_value = _ideas(3)
    mock_rank.return_value = _ideas(3)

    result = _run_analysis_pipeline(_data(), "https://x.devpost.com")

    assert result["prediction_id"]
    assert len(result["ideas"]) == 3


@patch("src.analyzer.pipeline.parse_hackathon_from_url", return_value={})
def test_analyze_hackathon_returns_error_when_parse_fails(mock_parse):
    """Непарситься URL -> зрозумілий error, а не порожній конвеєр."""
    result = analyze_hackathon("https://broken.devpost.com")
    assert result == {"error": "Failed to parse hackathon URL"}
    mock_parse.assert_called_once()


@patch("src.scraper.http_client.safe_get", return_value=None)  # без мережі
@patch("src.analyzer.pipeline.rank_ideas")
@patch("src.analyzer.pipeline.generate_winning_ideas")
@patch("src.analyzer.pipeline.analyze_hackathon_profile")
@patch("src.analyzer.pipeline.set_cache")
@patch("src.analyzer.pipeline.get_cached", return_value=None)
@patch("src.analyzer.pipeline.extract_hard_constraints_with_ai")
@patch("src.analyzer.pipeline.fetch_and_clean_rules")
@patch("src.analyzer.pipeline.get_connection")
def test_analyze_hackathon_offline_runs_full_pipeline(
    mock_conn, mock_rules, mock_constraints, mock_get_cached, mock_set_cache,
    mock_profile, mock_ideas, mock_rank, mock_safe_get,
):
    """Офлайн-вхід: HTML -> хеш-ключ кешу -> той самий конвеєр."""
    mock_profile.return_value = {}
    mock_ideas.return_value = _ideas(3)
    mock_rank.return_value = _ideas(3)
    mock_conn.return_value = MagicMock()

    result = analyze_hackathon_offline(HTML)

    assert result["prediction_id"]
    # Ключ кешу будується від хешу контенту, а не від URL
    cache_keys = [c[0][0] for c in mock_get_cached.call_args_list if c[0]]
    assert any(str(k).startswith("offline_") or len(str(k)) == 32 for k in cache_keys)

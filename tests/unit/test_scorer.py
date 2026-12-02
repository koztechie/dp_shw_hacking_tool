"""Тести скорингу ідей (етап 12 PLAN_64).

`scorer.score_idea` / `rank_ideas` — місце, де народжується відсоток
«ймовірності перемоги» в інтерфейсі. До етапу покриття було 17.8%.
Усі важкі залежності (модель, ШІ-суддя, Sentence-BERT) замокані:
тести перевіряють САМУ АРИФМЕТИКУ і гілки ваг — те, що дає точність.
"""
from unittest.mock import MagicMock, patch

import numpy as np

import pytest

from src.analyzer import scorer


IDEA = {
    "title": "Smart Aid",
    "tagline": "Helps clinics",
    "solution": "A platform for education and health access in rural areas.",
    "tech_stack": ["python", "fastapi"],
    "problem": "education and health access is poor",
    "sponsor_tech_used": ["AWS"],
    "target_track": "Health Track",
}


def _hackathon(**overrides):
    data = {
        "title": "Test Hack",
        "prize_total": "$10,000",
        "participant_count": 200,
        "themes": ["AI", "Machine Learning"],
        "judging_criteria": "Innovation",
        "judges_info": "Experts",
    }
    data.update(overrides)
    return data


@patch("src.analyzer.scorer.explain_prediction", return_value=" explanation")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value=" advice")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_score_idea_tech_heavy_uses_07_03_weights(mock_ml, mock_judge, mock_causal, mock_xai):
    """Теми 'ai/ml' -> вага ML 0.7, судді 0.3."""
    mock_ml.return_value = 0.8
    mock_judge.return_value = {"judge_score": 0.9, "critique": "solid"}

    idea = dict(IDEA)
    score = scorer.score_idea(idea, _hackathon())

    expected = 0.8 * 0.7 + 0.9 * 0.3
    assert abs(score - expected) < 1e-9
    assert idea["causal_advice"] == " advice"
    assert idea["xai_explanation"] == " explanation"


@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_score_idea_soft_heavy_uses_04_06_weights(mock_ml, mock_judge, mock_causal, mock_xai):
    """Теми 'social/education' -> вага ML 0.4, судді 0.6."""
    mock_ml.return_value = 0.8
    mock_judge.return_value = {"judge_score": 0.9, "critique": "ok"}

    score = scorer.score_idea(dict(IDEA), _hackathon(themes=["Social Impact", "Education"]))
    expected = 0.8 * 0.4 + 0.9 * 0.6
    assert abs(score - expected) < 1e-9


@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_score_idea_neutral_themes_use_06_04_weights(mock_ml, mock_judge, mock_causal, mock_xai):
    mock_ml.return_value = 0.8
    mock_judge.return_value = {"judge_score": 0.9, "critique": "ok"}

    score = scorer.score_idea(dict(IDEA), _hackathon(themes=["Cooking"]))
    expected = 0.8 * 0.6 + 0.9 * 0.4
    assert abs(score - expected) < 1e-9


@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_low_confidence_shifts_weight_towards_judge(mock_ml, mock_judge, mock_causal, mock_xai):
    """ML=0.5 -> впевненість 0 -> вагу зсуваємо до судді (-0.15/+0.15)."""
    mock_ml.return_value = 0.5
    mock_judge.return_value = {"judge_score": 1.0, "critique": "perfect"}

    score = scorer.score_idea(dict(IDEA), _hackathon())
    # 0.5 * (0.7-0.15) + 1.0 * (0.3+0.15)
    expected = 0.5 * 0.55 + 1.0 * 0.45
    assert abs(score - expected) < 1e-9


@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_final_score_is_capped_at_099(mock_ml, mock_judge, mock_causal, mock_xai):
    mock_ml.return_value = 1.0
    mock_judge.return_value = {"judge_score": 1.0, "critique": "perfect"}

    score = scorer.score_idea(dict(IDEA), _hackathon())
    assert score == 0.99, f"очікував ковпачок 0.99, отримано {score}"


@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_features_extracted_from_idea_and_hackathon(mock_ml, mock_judge, mock_causal, mock_xai):
    """Ознаки: приз із рядка, учасники за замовчуванням, густота, соц. кут."""
    mock_ml.return_value = 0.5
    mock_judge.return_value = {"judge_score": 0.5, "critique": "meh"}

    scorer.score_idea(dict(IDEA), _hackathon(prize_total="$10,000", participant_count=None))

    features = mock_ml.call_args[0][0]
    assert features["prize_numeric"] == 10000, features["prize_numeric"]
    assert features["competition_density"] == 2.5, "200/40 або 100/40 за замовчуванням"
    assert features["has_social_angle"] is True
    assert features["tech_count"] == 2
    assert features["sponsor_challenge_match"] is True
    assert features["uses_sponsor_tech"] is True


@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_judge_fallback_when_ai_unavailable(mock_ml, mock_judge, mock_causal, mock_xai):
    """Якщо ШІ недоступний -> фолбек 0.65, а не крах."""
    mock_ml.return_value = 0.9
    mock_judge.return_value = {"error": "All APIs unavailable", "fallback": True}

    idea = dict(IDEA)
    score = scorer.score_idea(idea, _hackathon())
    # 0.9*0.7 + 0.65*0.3 (впевненість |0.9-0.5|*2 = 0.8 >= 0.3 -> без зсуву ваг)
    expected = 0.9 * 0.7 + 0.65 * 0.3
    assert abs(score - expected) < 1e-9


@patch("src.analyzer.scorer.EmbedderSingleton")
@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_rank_ideas_sorts_desc_and_sets_semantic_features(
    mock_ml, mock_judge, mock_causal, mock_xai, mock_singleton
):
    """rank_ideas: сортування за спаданням, PCA-ознаки, обов'язковий cleanup."""
    mock_singleton.get_model.return_value = MagicMock(
        encode=MagicMock(
            # PCA(n_components=3) потребує щонайменше 3 ознаки в ембедингу
            return_value=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        )
    )
    mock_singleton.cleanup.return_value = None

    scores = iter([0.9, 0.2, 0.5])
    mock_ml.side_effect = lambda features: next(scores)
    mock_judge.return_value = {"judge_score": 0.5, "critique": "ok"}

    ideas = [{"title": "A", "solution": "s1"}, {"title": "B", "solution": "s2"}, {"title": "C", "solution": "s3"}]
    ranked = scorer.rank_ideas(ideas, _hackathon())

    assert [i["title"] for i in ranked] == ["A", "C", "B"]
    assert all("semantic_pca_1" in i for i in ranked)
    assert all("win_probability" in i for i in ranked)
    mock_singleton.cleanup.assert_called()


@patch("src.analyzer.scorer.EmbedderSingleton")
@patch("src.analyzer.scorer.explain_prediction", return_value="x")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value="c")
@patch("src.analyzer.scorer.generate_json_with_failover")
@patch("src.analyzer.scorer.predict_win_probability")
def test_rank_ideas_survives_embedder_failure(
    mock_ml, mock_judge, mock_causal, mock_xai, mock_singleton
):
    """Якщо Sentence-BERT недоступний — ідеї все одно оцінюються (і cleanup відбувається)."""
    mock_singleton.get_model.side_effect = RuntimeError("model not downloaded")
    mock_singleton.cleanup.return_value = None
    mock_ml.return_value = 0.7
    mock_judge.return_value = {"judge_score": 0.7, "critique": "ok"}

    ranked = scorer.rank_ideas([{"title": "A", "solution": "s"}], _hackathon())
    assert len(ranked) == 1
    assert ranked[0]["win_probability"] > 0
    mock_singleton.cleanup.assert_called()


@patch("src.analyzer.scorer.EmbedderSingleton")
def test_rank_ideas_empty_list_is_safe(mock_singleton):
    mock_singleton.cleanup.return_value = None
    assert scorer.rank_ideas([], _hackathon()) == []
    mock_singleton.cleanup.assert_called()


def test_safe_len_edges():
    assert scorer._safe_len(None) == 0
    assert scorer._safe_len("") == 0
    assert scorer._safe_len("abc") == 3
    assert scorer._safe_len([1, 2]) == 2
    assert scorer._safe_len({"a": 1}) == 1
    assert scorer._safe_len(42) == 0


# ── Етап 30: scorer не бере post-hoc ознаки для нових ідей ──────────────


@patch("src.analyzer.scorer.explain_prediction", return_value="")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value=[])
@patch("src.analyzer.scorer.generate_json_with_failover",
       return_value={"judge_score": 0.65, "critique": "ok"})
@patch("src.analyzer.scorer.predict_win_probability")
def test_scorer_uses_only_prehoc_features(mock_ml, mock_judge, mock_causal, mock_xai):
    mock_ml.return_value = 0.5  # інакше MagicMock замість float у `confidence`
    """Приймання етапа 30: `scorer` НЕ бере post-hoc фічі для нових ідей.

    Саме це й робило передбачення битим: модель навчалась на реальних
    проєктах, де `commit_count_48h`/`github_stars`/`likes` — справжні
    числа, а на інференсі для нової ідеї їх ще не існувало. Раніше scorer
    хардкодив їх 0 (чесно) АБО `has_video_demo: True` (брехня: «демо вже
    є») — і одне й те саме число отримувало два різних змісти.

    Тепер post-hoc ознаки взагалі не потрапляють у словник.
    """
    from config.features import POSTHOC_FEATURES, PREHOC_FEATURES

    scorer.score_idea(dict(IDEA), _hackathon())

    features = mock_ml.call_args[0][0]
    built = set(features)

    # Головне: жодної post-hoc ознаки
    assert not (built & set(POSTHOC_FEATURES)), (
        f"scorer підставив post-hoc ознаки для нової ідеї: "
        f"{sorted(built & set(POSTHOC_FEATURES))}"
    )
    # І тільки pre-hoc
    assert built <= set(PREHOC_FEATURES), (
        f"поза PREHOC_FEATURES: {sorted(built - set(PREHOC_FEATURES))}"
    )
    # Рівно всі pre-hoc (жодної не пропущено — інакше модель отримає 0)
    assert built == set(PREHOC_FEATURES)

    # Спеціально: раніше тут стояла брехня `has_video_demo: True`
    assert "has_video_demo" not in features
    # І `title` — це не ознака, він теж прибраний
    assert "title" not in features


@patch("src.analyzer.scorer.explain_prediction", return_value="")
@patch("src.analyzer.scorer.get_counterfactual_advice", return_value=[])
@patch("src.analyzer.scorer.generate_json_with_failover",
       return_value={"judge_score": 0.65, "critique": "ok"})
@patch("src.analyzer.scorer.predict_win_probability")
def test_scorer_features_match_model_schema(mock_ml, mock_judge, mock_causal, mock_xai):
    mock_ml.return_value = 0.5
    """Слова́рник scorer'а має рівно ті ознаки, що й `ML_FEATURES`.

    Гард від «тихого розходження»: раніше scorer не імпортував
    `config.features` узагалі — бракувало `github_metrics_available`, а
    `title` (не ознака) зайво висів у словнику. Тепер обидва напрямки
    ловить `build_prehoc_features`.
    """
    from config.features import ML_FEATURES

    scorer.score_idea(dict(IDEA), _hackathon())

    features = mock_ml.call_args[0][0]
    # `title` не ознака; `ML_FEATURES` = PREHOC ∪ POSTHOC, а scorer бере
    # лише PREHOC — тож звіряємо з PREHOC, а не з ML (див. попередній тест).
    from config.features import PREHOC_FEATURES

    assert list(features) == list(PREHOC_FEATURES), (
        "порядок/склад ознак scorer'а розійшовся з config/features.py"
    )
    assert set(features) <= set(ML_FEATURES)


def test_build_prehoc_features_rejects_unknown_key():
    """Гард: додав пост-hoc ознаку в scorer — отримав зрозумілу помилку."""
    with patch.dict("os.environ", {}):
        values = scorer.build_prehoc_features(dict(IDEA), _hackathon())
    assert set(values) <= set(
        __import__("config.features", fromlist=["PREHOC_FEATURES"]).PREHOC_FEATURES
    )

    # Гілка 1: у словнику ознака, якої НЕМАЄ в PREHOC (додав post-hoc)
    from config.features import PREHOC_FEATURES

    with patch("src.analyzer.scorer.PREHOC_FEATURES",
               tuple(k for k in PREHOC_FEATURES if k != "team_size")):
        with pytest.raises(ValueError, match="поза PREHOC_FEATURES"):
            scorer.build_prehoc_features(dict(IDEA), _hackathon())

    # Гілка 2: у PREHOC ознака, якої scorer НЕ будує (пропустив) — тоді
    # модель отримала б 0 замість значення, і це теж витік.
    with patch("src.analyzer.scorer.PREHOC_FEATURES",
               PREHOC_FEATURES + ("extra_feature",)):
        with pytest.raises(ValueError, match="не будує всі PREHOC-ознаки"):
            scorer.build_prehoc_features(dict(IDEA), _hackathon())

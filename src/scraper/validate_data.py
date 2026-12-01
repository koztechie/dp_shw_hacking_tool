import sys
from pathlib import Path
import duckdb

# Гарантуємо правильні шляхи імпорту

from config.settings import DB_PATH

def validate():
    db_file = Path(DB_PATH)
    if not db_file.exists():
        print(f"❌ База даних не знайдена: {DB_PATH}")
        print("Будь ласка, зачекайте на створення бази оркестратором.")
        return

    print("=== АНАЛІТИКА БАЗИ ДАНИХ (DuckDB) ===")
    
    try:
        # read_only=True дозволяє читати БД навіть якщо оркестратор у цей час записує дані
        con = duckdb.connect(DB_PATH, read_only=True)
        
        # Базова статистика
        h_count = con.execute("SELECT COUNT(*) FROM hackathons").fetchone()[0]
        p_count = con.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
        w_count = con.execute("SELECT COUNT(*) FROM projects WHERE is_winner = TRUE").fetchone()[0]
        
        # Обчислення відсотка переможців (Win Rate)
        win_rate_val = con.execute("SELECT AVG(CAST(is_winner AS INT)) FROM projects").fetchone()[0]
        win_rate = f"{win_rate_val * 100:.2f}%" if win_rate_val is not None else "0.00%"
        
        print(f"🏆 Хакатонів у базі: {h_count}")
        print(f"🚀 Проектів зібрано: {p_count}")
        print(f"🏅 З них переможців: {w_count}")
        print(f"📊 Загальний Win rate: {win_rate}")

        # Аудит міток (етап 20 PLAN_64): бейдж треку != перемога,
        # тому реальні позитиви — це grand+track, а не is_winner.
        print("\n=== АУДИТ МІТОК (award_type) ===")
        from src.analyzer.award_classifier import audit_awards

        for award_type, cnt in con.execute(
            f"""SELECT award_type, COUNT(*) FROM projects
                GROUP BY 1 ORDER BY COUNT(*) DESC"""
        ).fetchall():
            print(f"  {str(award_type):<14} {cnt}")

        audit = audit_awards(con)
        positive_pct = (audit["positive"] / audit["total"] * 100) if audit["total"] else 0.0
        raw_pct = (w_count / p_count * 100) if p_count else 0.0
        print(f"  📌 Базовий is_winner (сире):   {w_count}/{p_count} = {raw_pct:.2f}%")
        print(f"  📌 Реальні перемоги (grand+track): {audit['positive']}/{audit['total']} = {positive_pct:.2f}%")
        print(
            f"  📌 Прибрано хибних позитивів: "
            f"{w_count - audit['positive']} ({w_count - audit['positive']}/{w_count})"
        )
        print(
            f"  {'✅ Аудит пройдено' if audit['ok'] else '❌ Аудит НЕ пройшов'}: "
            f"NULL={audit['nulls']}, невідомих={audit['unknown_values']}, "
            f"дрейф={audit['drift']}"
            + (f", приклади={audit['drift_samples']}" if audit["drift"] else "")
        )
        
        # Аналіз найпопулярніших технологій серед ПЕРЕМОЖЦІВ
        print("\n=== ТОП-20 ТЕХНОЛОГІЙ ПЕРЕМОЖЦІВ ===")
        
        query = """
            SELECT tag, COUNT(*) as cnt
            FROM (
                SELECT unnest(from_json(tech_tags, '["VARCHAR"]')) as tag
                FROM projects 
                WHERE is_winner = TRUE 
                  AND tech_tags IS NOT NULL 
                  AND tech_tags != '[]'
            )
            GROUP BY tag 
            ORDER BY cnt DESC 
            LIMIT 20
        """
        
        result = con.execute(query).fetchall()
        
        if not result:
            print("  [Інформація] Теги переможців поки відсутні (або база збирається).")
        else:
            for i, row in enumerate(result, 1):
                print(f"  {i:>2}. {row[0]:<25} ({row[1]} перемог)")
                
    except Exception as e:
        print(f"❌ Помилка під час зчитування даних: {e}")
    finally:
        if 'con' in locals():
            con.close()

if __name__ == "__main__":
    validate()

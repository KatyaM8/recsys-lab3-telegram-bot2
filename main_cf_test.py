# main_cf_test.py

from cf.data_loader import load_ratings, load_movies, build_user_item_dict
from cf.similarity import build_item_similarity_matrix
from cf.recommender import recommend_items_for_user


def main() -> None:
    # 1. Загружаем данные MovieLens
    ratings_df = load_ratings("data/u.data")
    movies_df = load_movies("data/u.item")

    # 2. Строим структуру user_id -> {movie_id: rating}
    user_ratings = build_user_item_dict(ratings_df)

    # 3. Строим матрицу похожести фильмов
    print("Строю матрицу похожести фильмов, это может занять немного времени...")
    sim_matrix = build_item_similarity_matrix(user_ratings, min_common_users=3)
    print("Матрица похожести построена.")

    # 4. Берём какого-нибудь пользователя из датасета, например user_id = 1
    user_id = 1

    # Список всех фильмов
    all_items = movies_df["movie_id"].tolist()

    # 5. Строим рекомендации для этого пользователя
    recs = recommend_items_for_user(
        user_id=user_id,
        ratings_by_user=user_ratings,
        sim_matrix=sim_matrix,
        all_items=all_items,
        n=5,
        min_pred_rating=3.5,
    )

    # 6. Печатаем рекомендации с названиями фильмов
    print(f"\nРекомендации для пользователя {user_id}:\n")

    if not recs:
        print("Ничего порекомендовать не удалось :(")
        return

    for movie_id, pred_rating in recs:
        title = movies_df.loc[movies_df["movie_id"] == movie_id, "title"].values[0]
        print(f"{title} (movie_id={movie_id}) — прогноз рейтинга {pred_rating:.2f}")


if __name__ == "__main__":
    main()

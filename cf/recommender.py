from typing import Dict, List, Tuple
from .similarity import UserRatings, ItemSimMatrix


def predict_rating_for_item(
    user_id: int,
    item_id: int,
    ratings_by_user: UserRatings,
    sim_matrix: ItemSimMatrix,
    k: int = 20
) -> float:
    """
    Прогнозирует рейтинг пользователя user_id для фильма item_id
    с использованием item-based collaborative filtering

    Параметры:
        user_id (int):
            Идентификатор пользователя, для которого делаем прогноз

        item_id (int):
            Идентификатор фильма, для которого хотим предсказать рейтинг

        ratings_by_user (UserRatings):
            Словарь оценок вида:
                user_id -> {movie_id: rating}
            (то,что строит функция build_user_item_dict)

        sim_matrix (ItemSimMatrix):
            Матрица похожести фильмов, (строится функцией
            build_item_similarity_matrix)
            Формат:
                item_id -> {другой_item_id: similarity}.

        k (int):
            Максимальное количество соседей (похожих фильмов),
            которые учитываются при вычислении прогноза

    Что делает:
        1. Берёт все фильмы, которые пользователь уже оценил
        2. Для каждого такого фильма j смотрит, есть ли сходство sim(item_id, j)
           с целевым фильмом item_id в матрице похожести
        3. Отбирает только те фильмы, у которых сходство != 0.0
        4. Сортирует их по модулю сходства |sim| по убыванию и оставляет топ-k
        5. Считает взвешенное среднее:
               числитель = sum( sim(i,j) * r_{u,j} )
               знаменатель = sum( |sim(i,j)| )
        6. Если невозможно посчитать (например, нет соседей или denom = 0),
           возвращает 0.0 как "нет прогноза"

    Возвращает:
        float:
            Прогнозируемый рейтинг пользователя user_id для фильма item_id
            Если предсказать нельзя — возвращает 0.0
    """
    # 1. Получаем словарь оценок данного пользователя
    user_items = ratings_by_user.get(user_id, {})

    # Если пользователь ещё ничего не оценивал — персонально прогноз не построить
    if not user_items:
        return 0.0

    # Список соседей (похожих фильмов), которые уже оценил пользователь:
    # каждый элемент — (similarity, rating)
    neighbors: List[Tuple[float, float]] = []

    # 2. Проходим по всем фильмам, которые пользователь уже оценил
    for rated_item_id, rating in user_items.items():
        # Если это тот же самый фильм, для которого строим прогноз — пропускаем
        if rated_item_id == item_id:
            continue

        # 3. Получаем сходство между целевым фильмом и уже оцененным
        # sim_matrix[item_id] — словарь похожих на item_id фильмов
        # .get(..., 0.0) — если похожесть не найдена, считаем её 0.0
        sim = sim_matrix.get(item_id, {}).get(rated_item_id, 0.0)

        if sim != 0.0:
            # Если есть ненулевое сходство — добавляем в список соседей
            neighbors.append((sim, rating))

    # Если нет ни одного похожего фильма, по которому можно судить — возвращаем 0.0
    if not neighbors:
        return 0.0

    # 4. Сортируем соседей по модулю сходства |sim| (по убыванию)
    #    Сначала определим отдельную функцию-ключ (без lambda)
    def abs_similarity_key(pair: Tuple[float, float]) -> float:
        # pair[0] — это sim, pair[1] — rating
        return abs(pair[0])

    neighbors.sort(key=abs_similarity_key, reverse=True)

    # Оставляем только топ-k наиболее "сильных" соседей
    neighbors = neighbors[:k]

    # 5. Вычисляем числитель и знаменатель формулы item-based CF

    # числитель: sum( sim(i,j) * r_{u,j} )
    numerator = 0.0
    # знаменатель: sum( |sim(i,j)| )
    denominator = 0.0

    for sim, rating in neighbors:
        numerator += sim * rating
        denominator += abs(sim)

    # Защита от деления на ноль (на случай каких-то пограничных ситуаций)
    if denominator == 0.0:
        return 0.0

    predicted_rating = numerator / denominator
    return predicted_rating


def recommend_items_for_user(
    user_id: int,
    ratings_by_user: UserRatings,
    sim_matrix: ItemSimMatrix,
    all_items: List[int],
    n: int = 5,
    min_pred_rating: float = 3.5
) -> List[Tuple[int, float]]:
    """
    Строит топ-N рекомендаций для пользователя user_id
    на основе item-based CF.

    Параметры:
        user_id (int):
            Идентификатор пользователя, для которого строим рекомендации

        ratings_by_user (UserRatings):
            Словарь оценок вида:
                user_id -> {movie_id: rating}.
            Используется для того, чтобы:
                - знать, какие фильмы пользователь уже оценил,
                - передавать эту структуру в predict_rating_for_item

        sim_matrix (ItemSimMatrix):
            Матрица похожести фильмов (item_id -> {другой_item_id: similarity}),
            предварительно построенная из всех пользовательских оценок

        all_items (List[int]):
            Список всех доступных фильмов (всех movie_id), по которым
            теоретически можно рекомендовать

        n (int):
            Сколько фильмов вернуть в качестве рекомендаций (топ-N)

        min_pred_rating (float):
            Минимальное значение предсказанного рейтинга, при котором
            фильм считается "достойным рекомендаций"
            Например, 3.5 означает, что фильмы с прогнозом ниже 3.5
            мы не считаем рекомендациями

    Что делает:
        1. Определяет множество фильмов, которые пользователь уже оценил
        2. Формирует список кандидатов:
           все фильмы из all_items, кроме уже оценённых
        3. Для каждого кандидата вызывает predict_rating_for_item и получает
           прогнозируемый рейтинг
        4. Отбирает только те фильмы, у которых прогноз >= min_pred_rating
        5. Сортирует оставшиеся фильмы по прогнозируемому рейтингу
           по убыванию
        6. Возвращает первые n фильмов

    Возвращает:
        List[Tuple[int, float]]:
            Список кортежей (movie_id, predicted_rating), длиной до n элементов
            отсортированный по предсказанному рейтингу по убыванию
            Если хороших кандидатов нет — может вернуть пустой список
    """
    # 1. Множество фильмов, которые пользователь уже оценил
    already_rated = set(ratings_by_user.get(user_id, {}).keys())

    # 2. Кандидаты на рекомендацию — все фильмы, которые пользователь ещё не оценивал
    candidates: List[int] = [
        item_id for item_id in all_items if item_id not in already_rated
    ]

    predictions: List[Tuple[int, float]] = []

    # 3. Для каждого кандидата считаем прогноз рейтинга
    for item_id in candidates:
        predicted_rating = predict_rating_for_item(
            user_id=user_id,
            item_id=item_id,
            ratings_by_user=ratings_by_user,
            sim_matrix=sim_matrix,
        )

        # Если предсказание вообще получилось (не 0.0)
        # и оно выше порога min_pred_rating — добавляем в список
        if predicted_rating > 0.0 and predicted_rating >= min_pred_rating:
            predictions.append((item_id, predicted_rating))

    # 4. Сортируем кандидатов по предсказанному рейтингу по убыванию
    def predicted_rating_key(pair: Tuple[int, float]) -> float:
        # pair[0] — movie_id, pair[1] — predicted_rating
        return pair[1]

    predictions.sort(key=predicted_rating_key, reverse=True)

    # 5. Возвращаем топ-N рекомендаций
    return predictions[:n]

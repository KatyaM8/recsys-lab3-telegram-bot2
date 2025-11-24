from typing import Dict, List, Set, Tuple
import math

# user_id -> {movie_id: rating}
UserRatings = Dict[int, Dict[int, float]]
# item_id -> {other_item_id: similarity}
ItemSimMatrix = Dict[int, Dict[int, float]]


def pearson_similarity(
    item_i: int,
    item_j: int,
    ratings_by_user: UserRatings,
    min_common_users: int = 2
) -> float:
    """
    Вычисляет меру сходства (similarity) между двумя фильмами item_i и item_j
    на основе коэффициента корреляции Пирсона

    Параметры:
        item_i (int): id первого фильма.
        item_j (int): id второго фильма.
        ratings_by_user (UserRatings): словарь оценок вида
            user_id -> {movie_id: rating}.
        min_common_users (int): минимальное количество пользователей,
            которые должны оценить оба фильма, чтобы мы считали
            похожесть значимой. Если общих пользователей меньше,
            возвращаем 0.0

    Что делает:
        1. Находит пользователей, которые оценили и item_i, и item_j
        2. Если таких меньше min_common_users — возвращает 0.0
        3. Строит два списка оценок: ratings_i и ratings_j
        4. Находит средние оценки по этим спискам
        5. Считает числитель и знаменатель формулы Пирсона:
           sim = sum((ri - mean_i)*(rj - mean_j)) /
                 (sqrt(sum((ri - mean_i)^2)) * sqrt(sum((rj - mean_j)^2)))
        6. Если знаменатель 0 (нет вариации) — возвращает 0.0

    Возвращает:
        float: коэффициент корреляции Пирсона в диапазоне [-1.0, 1.0],
               либо 0.0, если нельзя корректно посчитать сходство
    """
    common_users: List[int] = []

    # 1. Находим всех пользователей, оценивших оба фильма
    for user_id, items in ratings_by_user.items():
        if item_i in items and item_j in items:
            common_users.append(user_id)

    n = len(common_users)
    if n < min_common_users:
        # Слишком мало общих пользователей — не доверяем такой корреляции
        return 0.0

    # 2. Собираем списки оценок для общих пользователей
    ratings_i = [ratings_by_user[u][item_i] for u in common_users]
    ratings_j = [ratings_by_user[u][item_j] for u in common_users]

    # 3. Считаем средние оценки по этим пользователям
    mean_i = sum(ratings_i) / n
    mean_j = sum(ratings_j) / n

    # 4. Числитель корреляции: сумма произведений отклонений от среднего
    num = sum((ri - mean_i) * (rj - mean_j) for ri, rj in zip(ratings_i, ratings_j))

    # 5. Знаменатель: произведение корней из сумм квадратов отклонений
    den_i = math.sqrt(sum((ri - mean_i) ** 2 for ri in ratings_i))
    den_j = math.sqrt(sum((rj - mean_j) ** 2 for rj in ratings_j))

    # 6. Если у одного из фильмов нет разброса оценок, корреляция не определена
    if den_i == 0 or den_j == 0:
        return 0.0

    return num / (den_i * den_j)


def build_item_similarity_matrix(
    ratings_by_user: UserRatings,
    min_common_users: int = 2
) -> ItemSimMatrix:
    """
    Строит матрицу похожести между фильмами (item-based similarity matrix)
    на основе коэффициента корреляции Пирсона

    Параметры:
        ratings_by_user (UserRatings): словарь оценок вида
            user_id -> {movie_id: rating}
        min_common_users (int): минимальное количество общих пользователей
            для расчёта сходства между двумя фильмами

    Что делает:
        1. Собирает множество всех фильмов, которые кто-либо оценивал
        2. Инициализирует словарь sim_matrix: item_id -> {other_item_id: similarity}
        3. Для каждой пары фильмов (i, j), i < j:
           - считает pearson_similarity(i, j, ratings_by_user, min_common_users);
           - если сходство != 0.0, записывает его в матрицу симметрично:
             sim_matrix[i][j] = sim и sim_matrix[j][i] = sim
        4. В результате получается разреженная матрица похожести
           (храним только ненулевые значения)

    Возвращает:
        ItemSimMatrix: словарь вида
            {
               item_i: {item_j: similarity_ij, item_k: similarity_ik, ...},
               item_j: {item_i: similarity_ij, ...},
               ...
            }
    """
    # 1. Собираем множество всех фильмов
    items: Set[int] = set()
    for items_dict in ratings_by_user.values():
        items.update(items_dict.keys())

    items_list: List[int] = list(items)

    # 2. Инициализируем матрицу похожести
    sim_matrix: ItemSimMatrix = {item_id: {} for item_id in items_list}

    # 3. Двойной цикл по всем парам фильмов (только верхний треугольник)
    for i_idx in range(len(items_list)):
        item_i = items_list[i_idx]
        for j_idx in range(i_idx + 1, len(items_list)):
            item_j = items_list[j_idx]

            sim = pearson_similarity(item_i, item_j, ratings_by_user, min_common_users)

            if sim != 0.0:
                # Записываем симметрично: sim(i, j) == sim(j, i)
                sim_matrix[item_i][item_j] = sim
                sim_matrix[item_j][item_i] = sim

    return sim_matrix



def get_top_k_similar_items(
    item_id: int,
    sim_matrix: ItemSimMatrix,
    k: int = 10
) -> List[Tuple[int, float]]:
    """
    Возвращает топ-k наиболее похожих фильмов для заданного фильма

    Параметры:
        item_id (int): id фильма, для которого ищем похожие
        sim_matrix (ItemSimMatrix): матрица схожести фильмов
            (результат работы build_item_similarity_matrix)
        k (int): сколько похожих фильмов вернуть.

    Что делает:
        1. Берёт словарь похожести для данного item_id: sim_matrix[item_id]
        2. Преобразует его в список пар (другой_фильм, similarity)
        3. Сортирует по similarity по убыванию
        4. Возвращает первые k элементов

    Возвращает:
        List[Tuple[int, float]]: список из k кортежей (movie_id, similarity),
        отсортированный по убыванию похожести
        Если про фильм ничего не знаем — возвращает пустой список
    """
    if item_id not in sim_matrix:
        return []

    neighbors = list(sim_matrix[item_id].items())
    neighbors.sort(key=lambda x: x[1], reverse=True)

    return neighbors[:k]
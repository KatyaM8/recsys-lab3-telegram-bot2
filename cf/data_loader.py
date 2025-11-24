from typing import Dict
import pandas as pd

def load_ratings(path: str) -> pd.DataFrame:
    """
    Параметры:
        path (str): путь к файлу рейтингов

    Что делает:
        - читает табличный файл формата user_id, item_id, rating, timestamp
        - задаёт имена столбцов через names=[...], так как в файле нет заголовков
        - удаляет колонку timestamp как ненужную

    Возвращает:
        pd.DataFrame: таблицу с колонками ['user_id', 'movie_id', 'rating']
    """

    df = pd.read_csv(
        path,
        sep = "\t",
        names=["user_id", "movie_id", "rating", "timestamp"],
        encoding = 'latin-1'
    )
    return df[["user_id", "movie_id", "rating"]]


def load_movies(path: str) -> pd.DataFrame:
    """
    Загружает файл с информацией о фильмах 

    Параметры:
        path (str): путь к файлу u.item 

    Что делает:
        - читает файл, разделённый символом '|'
        - выбирает только первые 2 столбца: movie_id и title
        - переименовывает их в удобные названия

    Возвращает:
        pd.DataFrame: таблицу с колонками ['movie_id', 'title'].
    """

    df = pd.read_csv(
        path,
        sep = '|',
        header=None,
        encoding = 'latin-1'
    )
    df = df[[0,1]]
    df.columns = ["movie_id", "title"]
    return df

def build_user_item_dict(ratings_df: pd.DataFrame) -> Dict[int, Dict[int,float]]:

    """
    Преобразует DataFrame рейтингов в словарь вида:
        user_id -> {movie_id: rating}

    Параметры:
        ratings_df (pd.DataFrame): таблица с колонками ['user_id', 'movie_id', 'rating']

    Что делает:
        - перебирает строки DataFrame
        - для каждого пользователя создаёт вложенный словарь
          где ключ — movie_id, значение — рейтинг
        - формирует структуру, удобную для коллаборативной фильтрации

    Возвращает:
        dict: словарь словарей
    """

    user_ratings: Dict[int, Dict[int, float]] = {}

    for row in ratings_df.itertuples():
        user_id = int(row.user_id)
        movie_id = int(row.movie_id)
        rating = float(row.rating)

        if user_id not in user_ratings:
            user_ratings[user_id] = {} #если до этого не было то образовали словарь
        user_ratings[user_id][movie_id] = rating
    return user_ratings



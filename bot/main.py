import asyncio
from config import TELEGRAM_TOKEN
from aiogram import Bot, Dispatcher, Router, types
from aiogram.filters import CommandStart, Command
from typing import Dict
from aiogram.types import Message
import random

from cf.data_loader import load_ratings, load_movies, build_user_item_dict
from cf.similarity import build_item_similarity_matrix, UserRatings, ItemSimMatrix
from cf.recommender import recommend_items_for_user



MIN_RATINGS_FOR_RECS = 5  # порог для борьбы с "холодным стартом"
MIN_PRED_RATING = 3.5     # минимальный предсказанный рейтинг для рекомендаций
TOP_N_RECS = 5            # сколько фильмов рекомендовать


ratings_df = load_ratings("data/u.data")
movies_df = load_movies("data/u.item")

global_user_ratings: UserRatings = build_user_item_dict(ratings_df)

print("Строю матрицу похожести фильмов (item-based, Пирсон)...")
global_sim_matrix: ItemSimMatrix = build_item_similarity_matrix(
    global_user_ratings,
    min_common_users=3
)
print("Матрица похожести готова.")


all_items = movies_df["movie_id"].tolist()

# хранилище оценок пользователей телеграм
# telegram_user_id -> {movie_id: rating}
telegram_user_ratings: Dict[int, Dict[int, float]] = {}

router = Router()


#фильтр который срабатывает на команду старт
@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    """
    Обработчик команды /start

    Что получает:
        message: объект Message от aiogram, содержит информацию
                 о пользователе и тексте команды

    Что делает:
        - Отправляет приветствие
        - Кратко объясняет, что это за бот и как им пользоваться

    Что возвращает:
        Ничего (асинхронно отправляет ответ пользователю)
    """
    await message.answer(
        "Привет! 👋\n\n"
        "Я рекомендательный бот по фильмам на основе MovieLens 100k.\n"
        "Использую item-based collaborative filtering с корреляцией Пирсона.\n\n"
        "Команды:\n"
        "/rate — предложить фильм для оценки\n"
        "/recommend — получить персональные рекомендации\n\n"
        "Начни с команды /rate и поставь оценки хотя бы нескольким фильмам"
    )





@router.message(Command("rate"))
async def cmd_rate(message: Message) -> None:
    """
    Обработчик команды /rate

    Что получает:
        message: объект Message

    Что делает:
        - Выбирает случайный фильм из списка all_items
        - Находит его название в таблице movies_df
        - Просит пользователя оценить фильм через команду /rate_movie

    Что возвращает:
        Ничего (отправляет сообщение пользователю)
    """
    movie_id = random.choice(all_items)
    movie_row = movies_df[movies_df["movie_id"] == movie_id].iloc[0]
    title = movie_row["title"]

    await message.answer(
        f"Оцени, пожалуйста, фильм:\n"
        f"{title}\n\n"
        f"Отправь команду вида:\n"
        f"/rate_movie {movie_id} 1-5"
    )




@router.message(Command("rate_movie"))
async def cmd_rate_movie(message: Message) -> None:
    """
    Обработчик команды /rate_movie <movie_id> <rating>

    Что получает:
        message.text, например: "/rate_movie 50 4"

    Что делает:
        - Парсит id фильма и оценку
        - Проверяет корректность формата и диапазон рейтинга
        - Сохраняет оценку в словарь telegram_user_ratings
          для текущего пользователя
        - Сообщает, сколько всего оценок у пользователя сейчас

    Что возвращает:
        Ничего (только сообщения пользователю)
    """
    parts = message.text.split()

    if len(parts) != 3:
        await message.answer("Неверный формат команды. Пример: /rate_movie 50 4")
        return

    command_name = parts[0]
    movie_id_str = parts[1]
    rating_str = parts[2]

    try:
        movie_id = int(movie_id_str)
        rating = float(rating_str)
    except ValueError:
        await message.answer("movie_id должен быть числом, и рейтинг тоже (1-5)")
        return

    # Проверка диапазона рейтинга
    if rating < 1.0 or rating > 5.0:
        await message.answer("Рейтинг должен быть от 1 до 5.")
        return

    # ID пользователя Telegram
    user_id = message.from_user.id

    # Если у пользователя пока нет словаря оценок — создаём
    if user_id not in telegram_user_ratings:
        telegram_user_ratings[user_id] = {}

    # Сохраняем оценку
    telegram_user_ratings[user_id][movie_id] = rating

    num_ratings = len(telegram_user_ratings[user_id])

    # Ищем название фильма по movie_id
    title_row = movies_df[movies_df["movie_id"] == movie_id]
    if not title_row.empty:
        title = title_row.iloc[0]["title"]
    else:
        title = f"Фильм с id={movie_id}"


    await message.answer(
        f"Сохранил рейтинг {rating} для фильма: {title}.\n"
        f"Твоих оценок сейчас: {num_ratings}."
    )

    # Проверка порога для рекомендаций
    if num_ratings < MIN_RATINGS_FOR_RECS:
        await message.answer(
            f"Для рекомендаций нужно минимум {MIN_RATINGS_FOR_RECS} оценок.\n"
            f"Сейчас у тебя {num_ratings}. Оцени ещё фильмы через /rate."
        )






@router.message(Command("recommend"))
async def cmd_recommend(message: Message) -> None:
    """
    Обработчик команды /recommend

    Что получает:
        message: объект Message

    Что делает:
        - Проверяет, сколько оценок у пользователя есть
        - Если их меньше MIN_RATINGS_FOR_RECS — объясняет про "холодный старт"
        - Иначе:
            * Создаёт "объединённые" рейтинги: MovieLens + пользователь
            * Вызывает recommend_items_for_user для виртуального user_id
            * Находит названия фильмов и отправляет их пользователю

    Что возвращает:
        Ничего (отправляет сообщение с рекомендациями)
    """
    user_id = message.from_user.id

    user_ratings = telegram_user_ratings.get(user_id, {})
    num_ratings = len(user_ratings)

    if num_ratings < MIN_RATINGS_FOR_RECS:
        await message.answer(
            f"У тебя пока только {num_ratings} оценок.\n"
            f"Для персональных рекомендаций нужно минимум {MIN_RATINGS_FOR_RECS}.\n"
            "Поставь ещё несколько оценок через /rate, а потом возвращайся за рекомендациями."
        )
        return

    combined_ratings: UserRatings = dict(global_user_ratings)

    # Используем отрицательный id для различения "виртуального" пользователя
    virtual_user_id = -user_id
    combined_ratings[virtual_user_id] = user_ratings

    # Строим рекомендации, используя уже готовую матрицу похожести global_sim_matrix
    recs = recommend_items_for_user(
        user_id=virtual_user_id,
        ratings_by_user=combined_ratings,
        sim_matrix=global_sim_matrix,
        all_items=all_items,
        n=TOP_N_RECS,
        min_pred_rating=MIN_PRED_RATING
    )

    if not recs:
        await message.answer(
            "К сожалению, я не смог построить рекомендации.\n"
            "Попробуй поставить ещё несколько оценок разным фильмам."
        )
        return

    lines = []
    for movie_id, pred_rating in recs:
        row = movies_df[movies_df["movie_id"] == movie_id]
        if not row.empty:
            title = row.iloc[0]["title"]
        else:
            title = f"movie_id={movie_id}"
        lines.append(title + " — прогноз рейтинга " + str(round(pred_rating, 2)))

    await message.answer(
        "Твои персональные рекомендации:\n\n" + "\n".join(lines)
    )





async def main() -> None:
    """
    Точка входа для запуска бота.

    Что делает:
        - Создаёт экземпляры Bot и Dispatcher;
        - Подключает router с нашими хендлерами;
        - Запускает long polling.
    """
    bot = Bot(TELEGRAM_TOKEN)
    dp = Dispatcher()

    dp.include_router(router)

    print("Бот запущен. Ожидаю сообщения...")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
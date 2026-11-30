import os
import pandas as pd
from sqlalchemy import create_engine, text

TABLE_NAME = 'clean_users_churn'


#----------------------подключение к DB_DESTINATION---------------------
def get_destination_engine():
    """Engine для DB_DESTINATION_*. Читаем TABLE_NAME отсюда."""
    host = os.getenv("DB_DESTINATION_HOST")
    port = os.getenv("DB_DESTINATION_PORT")
    db_name = os.getenv("DB_DESTINATION_NAME")
    username = os.getenv("DB_DESTINATION_USER")
    password = os.getenv("DB_DESTINATION_PASSWORD")
    if not all([host, port, db_name, username, password]):
        raise ValueError("Не все переменные окружения для destination заданы")

    dsn = (
        f"postgresql+psycopg://{username}:{password}"
        f"@{host}:{port}/{db_name}?sslmode=disable"
    )
    
    engine = create_engine(
        dsn,
        pool_size=2,          # Максимум постоянных соединений в пуле
        max_overflow=1,       # Временные соединения сверх pool_size
        pool_pre_ping=True,   # Проверка соединения перед использованием
        pool_recycle=300,  
    )

    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print(f"✅ Подключение к destination '{db_name}' на {host}:{port}")
    except Exception as e:
        print(f"❌ Не удалось подключиться к destination: {e}")
        engine.dispose()
        raise

    return engine

#-----------------------загрузка TABLE_NAME из DB_DESTINATION--------------------
def load_clean_users_churn(table_name: str = TABLE_NAME) -> pd.DataFrame:
    """Загружает таблицу TABLE_NAME из DB_DESTINATION."""
    engine = get_destination_engine()
    try:
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query, engine)
        print(f"✅ Загружено {len(df)} строк из '{table_name}'")
        return df
    except Exception as e:
        print(f"❌ Ошибка загрузки '{table_name}': {e}")
        raise
    finally:
        engine.dispose()
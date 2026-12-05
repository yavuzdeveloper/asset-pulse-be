from sqlalchemy import text
from src.asset_pulse.db.session import engine

try:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT version()"))
        print("\nPostgreSQL connection successful!")
        print(result.scalar())

except Exception as e:
    print("\nDatabase connection error:")
    print(e)

finally:
    engine.dispose()
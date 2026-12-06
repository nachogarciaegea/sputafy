from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from . import config

config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    f"sqlite:///{config.DB_PATH}",
    connect_args={"check_same_thread": False},
)


@event.listens_for(engine, "connect")
def _enable_sqlite_fk(dbapi_connection, _):
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    from . import models  # noqa: F401  (registers models in Base.metadata)

    Base.metadata.create_all(bind=engine)
    _migrate()


def _migrate():
    """Apply lightweight schema migrations for existing deployments."""
    with engine.connect() as conn:
        for stmt in [
            "ALTER TABLE songs ADD COLUMN bpm REAL",
            "ALTER TABLE songs ADD COLUMN is_shared BOOLEAN NOT NULL DEFAULT 0",
            "ALTER TABLE users ADD COLUMN email VARCHAR(254)",
        ]:
            try:
                conn.execute(text(stmt))
                conn.commit()
            except Exception:
                pass  # column already exists

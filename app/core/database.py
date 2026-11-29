import logging
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.store.postgres import AsyncPostgresStore
from langgraph.store.postgres.base import PostgresIndexConfig
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.core.settings import settings

logger = logging.getLogger(__name__)


def _store_index_config() -> PostgresIndexConfig | None:
    if not settings.LAYERED_MEMORY_ENABLED or not settings.LAYERED_MEMORY_VECTOR_ENABLED:
        return None
    key = settings.MEM0_API_KEY or settings.DASHSCOPE_API_KEY or settings.OPENAI_API_KEY
    if key is None:
        logger.warning(
            "LAYERED_MEMORY_VECTOR_ENABLED=true but no embedding API key is configured; "
            "falling back to structured and lexical store search"
        )
        return None
    from langchain_openai import OpenAIEmbeddings

    use_dashscope_or_mem0 = bool(settings.MEM0_API_KEY or settings.DASHSCOPE_API_KEY)
    base_url = (
        (settings.MEM0_BASE_URL or settings.DASHSCOPE_BASE_URL) if use_dashscope_or_mem0 else None
    )
    model = settings.MEM0_EMBEDDING_MODEL or (
        settings.DASHSCOPE_EMBEDDING_MODEL if use_dashscope_or_mem0 else "text-embedding-3-small"
    )
    embed = OpenAIEmbeddings(
        model=model,
        api_key=key,
        base_url=base_url,
        dimensions=settings.LAYERED_MEMORY_EMBEDDING_DIMS,
        timeout=settings.LAYERED_MEMORY_SEARCH_TIMEOUT_SECONDS,
        max_retries=0,
    )
    logger.info(
        "Configured AsyncPostgresStore vector index model=%s dims=%d",
        model,
        settings.LAYERED_MEMORY_EMBEDDING_DIMS,
    )
    return PostgresIndexConfig(
        dims=settings.LAYERED_MEMORY_EMBEDDING_DIMS,
        embed=embed,
        fields=["text", "subject", "aliases"],
        distance_type="cosine",
    )


def validate_postgres_config() -> None:
    """
    Validate that all required PostgreSQL configuration is present.
    Raises ValueError if any required configuration is missing.
    """
    required_vars = [
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
    ]

    missing = [var for var in required_vars if not getattr(settings, var, None)]
    if missing:
        raise ValueError(
            f"Missing required PostgreSQL configuration: {', '.join(missing)}. "
            "These environment variables must be set to use PostgreSQL persistence."
        )

    if settings.POSTGRES_MIN_CONNECTIONS_PER_POOL > settings.POSTGRES_MAX_CONNECTIONS_PER_POOL:
        raise ValueError(
            f"POSTGRES_MIN_CONNECTIONS_PER_POOL ({settings.POSTGRES_MIN_CONNECTIONS_PER_POOL}) must be less than or equal to POSTGRES_MAX_CONNECTIONS_PER_POOL ({settings.POSTGRES_MAX_CONNECTIONS_PER_POOL})"
        )


def get_postgres_connection_string() -> str:
    """Build and return the PostgreSQL connection string from settings."""
    if settings.POSTGRES_PASSWORD is None:
        raise ValueError("POSTGRES_PASSWORD is not set")
    return make_conninfo(
        dbname=settings.POSTGRES_DB,
        user=settings.POSTGRES_USER,
        password=settings.POSTGRES_PASSWORD.get_secret_value(),
        host=settings.POSTGRES_HOST,
        port=settings.POSTGRES_PORT,
    )


@asynccontextmanager
async def get_postgres_saver():
    """Initialize and return a PostgreSQL saver instance based on a connection pool for more resilent connections."""
    validate_postgres_config()
    application_name = settings.POSTGRES_APPLICATION_NAME + "-" + "saver"

    async with AsyncConnectionPool(
        get_postgres_connection_string(),
        min_size=settings.POSTGRES_MIN_CONNECTIONS_PER_POOL,
        max_size=settings.POSTGRES_MAX_CONNECTIONS_PER_POOL,
        # Langgraph requires autocommmit=true and row_factory to be set to dict_row.
        # Application_name is passed so you can identify the connection in your Postgres database connection manager.
        kwargs={"autocommit": True, "row_factory": dict_row, "application_name": application_name},
        # makes sure that the connection is still valid before using it
        check=AsyncConnectionPool.check_connection,
    ) as pool:
        try:
            checkpointer = AsyncPostgresSaver(pool)  # type: ignore[bad-argument-type]
            await checkpointer.setup()
            yield checkpointer
        finally:
            await pool.close()


@asynccontextmanager
async def get_postgres_store():
    """
    Get a PostgreSQL store instance based on a connection pool for more resilent connections.

    Returns an AsyncPostgresStore instance that can be used with async context manager pattern.

    """
    validate_postgres_config()
    application_name = settings.POSTGRES_APPLICATION_NAME + "-" + "store"

    async with AsyncConnectionPool(
        get_postgres_connection_string(),
        min_size=settings.POSTGRES_MIN_CONNECTIONS_PER_POOL,
        max_size=settings.POSTGRES_MAX_CONNECTIONS_PER_POOL,
        # Langgraph requires autocommmit=true and row_factory to be set to dict_row
        # Application_name is passed so you can identify the connection in your Postgres database connection manager.
        kwargs={"autocommit": True, "row_factory": dict_row, "application_name": application_name},
        # makes sure that the connection is still valid before using it
        check=AsyncConnectionPool.check_connection,
    ) as pool:
        try:
            index_config = _store_index_config()
            store = AsyncPostgresStore(pool, index=index_config)  # type: ignore[bad-argument-type]
            await store.setup()
            yield store
        finally:
            await pool.close()

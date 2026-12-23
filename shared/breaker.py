"""Per-provider Redis-backed circuit breaker with 2s in-process read cache and injectable clock (hot path)."""

from collections.abc import Callable
import json
import logging
import time

from redis.exceptions import RedisError

from shared.config import RESILIENCE_CONFIG, ResilienceConfig

logger = logging.getLogger(__name__)

STATE_CLOSED = "CLOSED"
STATE_OPEN = "OPEN"
STATE_HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """Distributed per-provider circuit breaker backed by Redis with a short in-memory read cache."""

    def __init__(
        self,
        redis_client,
        *,
        failure_threshold: int = RESILIENCE_CONFIG.breaker_failure_threshold,
        window_seconds: float = RESILIENCE_CONFIG.breaker_window_seconds,
        open_seconds: float = RESILIENCE_CONFIG.breaker_open_seconds,
        cache_ttl_seconds: float = RESILIENCE_CONFIG.breaker_cache_ttl_seconds,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._redis = redis_client
        self.failure_threshold = failure_threshold
        self.window_seconds = window_seconds
        self.open_seconds = open_seconds
        self.cache_ttl_seconds = cache_ttl_seconds
        self._clock = clock
        self._cache: dict[str, tuple[float, str]] = {}
        self._dirty_failures: set[str] = set()
        self._seq = 0

    @classmethod
    def from_config(
        cls,
        redis_client,
        config: ResilienceConfig = RESILIENCE_CONFIG,
        clock: Callable[[], float] = time.time,
    ) -> "CircuitBreaker":
        """Build a CircuitBreaker configured from ResilienceConfig."""
        return cls(
            redis_client,
            failure_threshold=config.breaker_failure_threshold,
            window_seconds=config.breaker_window_seconds,
            open_seconds=config.breaker_open_seconds,
            cache_ttl_seconds=config.breaker_cache_ttl_seconds,
            clock=clock,
        )

    def clear_local_cache(self) -> None:
        """Clear the in-memory read cache (useful in tests)."""
        self._cache.clear()
        self._dirty_failures.clear()

    @staticmethod
    def _state_key(provider: str) -> str:
        return f"breaker:{provider}:state"

    @staticmethod
    def _failures_key(provider: str) -> str:
        return f"breaker:{provider}:failures"

    @staticmethod
    def _probe_key(provider: str) -> str:
        return f"breaker:{provider}:probe"

    async def _read_raw_state(self, provider: str) -> dict | None:
        if self._redis is None:
            return None
        try:
            raw = await self._redis.get(self._state_key(provider))
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Breaker Redis read skipped for %s: %s", provider, type(exc).__name__)
            return None
        if not raw:
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except json.JSONDecodeError:
            return None

    async def get_state(self, provider: str) -> str:
        """Return CLOSED, OPEN, or HALF_OPEN using a 2s in-process cache over Redis."""
        if provider == "mock":
            return STATE_CLOSED
        now = self._clock()
        cached = self._cache.get(provider)
        if cached is not None:
            cached_until, cached_state = cached
            if cached_until > now:
                return cached_state
            self._cache.pop(provider, None)

        data = await self._read_raw_state(provider)
        if data is None or data.get("state") != STATE_OPEN:
            self._cache[provider] = (now + self.cache_ttl_seconds, STATE_CLOSED)
            return STATE_CLOSED

        opened_at = float(data.get("opened_at", 0.0))
        elapsed = now - opened_at
        if elapsed < self.open_seconds:
            cache_until = min(now + self.cache_ttl_seconds, opened_at + self.open_seconds)
            self._cache[provider] = (cache_until, STATE_OPEN)
            return STATE_OPEN

        return STATE_HALF_OPEN

    async def allow_request(self, provider: str) -> tuple[bool, bool]:
        """Return (allowed, is_probe). In HALF_OPEN only one caller acquires the SET NX probe lock."""
        state = await self.get_state(provider)
        if state == STATE_CLOSED:
            return True, False
        if state == STATE_OPEN:
            return False, False

        if self._redis is None:
            return True, True
        try:
            probe_ttl = max(1, int(self.open_seconds))
            acquired = await self._redis.set(
                self._probe_key(provider), "1", ex=probe_ttl, nx=True
            )
            return (bool(acquired), bool(acquired))
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Breaker probe lock skipped for %s: %s", provider, type(exc).__name__)
            return True, True

    async def _set_open_in_redis(self, provider: str, now: float) -> None:
        if self._redis is None:
            return
        payload = json.dumps({"state": STATE_OPEN, "opened_at": now})
        state_ttl = max(60, int(self.open_seconds * 10))
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.set(self._state_key(provider), payload, ex=state_ttl)
                pipe.delete(self._failures_key(provider), self._probe_key(provider))
                await pipe.execute()
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Breaker Redis open write skipped for %s: %s", provider, type(exc).__name__)

    async def record_success(self, provider: str, *, was_probe: bool = False) -> None:
        """Close the breaker on probe success or after prior failures without wasting Redis calls."""
        if provider == "mock":
            return
        now = self._clock()
        should_clear_redis = was_probe or provider in self._dirty_failures
        self._dirty_failures.discard(provider)
        self._cache[provider] = (now + self.cache_ttl_seconds, STATE_CLOSED)

        if not should_clear_redis or self._redis is None:
            return
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.delete(
                    self._state_key(provider),
                    self._failures_key(provider),
                    self._probe_key(provider),
                )
                await pipe.execute()
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Breaker Redis close skipped for %s: %s", provider, type(exc).__name__)

    async def record_failure(self, provider: str, *, was_probe: bool = False) -> str:
        """Record a failure; opens immediately on probe failure or after threshold failures in window."""
        if provider == "mock":
            return STATE_CLOSED
        now = self._clock()
        raw_state = await self._read_raw_state(provider)
        is_half_open = was_probe or (
            raw_state is not None
            and raw_state.get("state") == STATE_OPEN
            and (now - float(raw_state.get("opened_at", 0.0))) >= self.open_seconds
        )
        if is_half_open:
            await self._set_open_in_redis(provider, now)
            self._dirty_failures.discard(provider)
            self._cache[provider] = (
                min(now + self.cache_ttl_seconds, now + self.open_seconds),
                STATE_OPEN,
            )
            return STATE_OPEN

        if self._redis is None:
            return STATE_CLOSED

        self._seq += 1
        cutoff = now - self.window_seconds
        member = f"{now}:{self._seq}"
        fail_key = self._failures_key(provider)
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.zremrangebyscore(fail_key, "-inf", cutoff)
                pipe.zadd(fail_key, {member: now})
                pipe.zcard(fail_key)
                pipe.expire(fail_key, max(1, int(self.window_seconds) + 5))
                results = await pipe.execute()
            count = int(results[2])
        except (RedisError, OSError, TimeoutError) as exc:
            logger.warning("Breaker Redis failure skipped for %s: %s", provider, type(exc).__name__)
            return STATE_CLOSED

        self._dirty_failures.add(provider)
        if count >= self.failure_threshold:
            await self._set_open_in_redis(provider, now)
            self._dirty_failures.discard(provider)
            self._cache[provider] = (
                min(now + self.cache_ttl_seconds, now + self.open_seconds),
                STATE_OPEN,
            )
            return STATE_OPEN

        self._cache[provider] = (now + self.cache_ttl_seconds, STATE_CLOSED)
        return STATE_CLOSED

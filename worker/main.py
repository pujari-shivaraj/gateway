"""Background worker process (off the hot path); logs a heartbeat every 60 seconds in Step 1."""

import asyncio
import logging
import signal

HEARTBEAT_INTERVAL_SECONDS = 60.0
logger = logging.getLogger("tomato.worker")


async def run_worker(
    interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
    stop_event: asyncio.Event | None = None,
) -> None:
    """Emit 'worker alive' every interval_seconds until stop_event is set."""
    event = stop_event or asyncio.Event()
    while not event.is_set():
        logger.info("worker alive")
        try:
            await asyncio.wait_for(event.wait(), timeout=interval_seconds)
        except TimeoutError:
            continue


def _install_signal_handlers(stop_event: asyncio.Event) -> None:
    """Register SIGINT/SIGTERM handlers to stop the worker loop cleanly when supported."""
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            # Windows event loops do not implement add_signal_handler.
            pass


async def _async_main() -> None:
    """Initialize signal handlers and run the worker loop."""
    stop_event = asyncio.Event()
    _install_signal_handlers(stop_event)
    await run_worker(stop_event=stop_event)


def main() -> None:
    """Configure logging and run the background worker process."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        asyncio.run(_async_main())
    except KeyboardInterrupt:
        logger.info("worker stopped")


if __name__ == "__main__":
    main()

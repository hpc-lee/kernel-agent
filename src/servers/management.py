import requests
import time
from loguru import logger


def test_server_connection(process, url, timeout: int = 5):
    """Test connection to a server and return whether it's available."""

    poll_interval = 0.25
    start_time = time.time()
    warned_exited = False
    while time.time() - start_time < timeout:
        # NOTE: We intentionally do NOT fail immediately if the launching process
        # appears to have exited. In practice this can happen with stale/zombie
        # processes or wrapper launchers, while the server endpoint is still
        # reachable (e.g., an already-running server on that port).
        if process is not None and process.poll() is not None and not warned_exited:
            warned_exited = True
            try:
                rc = process.poll()
            except Exception:
                rc = None
            logger.warning(
                f"⚠️ Server process for {url} appears to have exited (returncode={rc}); "
                f"continuing to probe {url}/health for up to {timeout}s."
            )
            # Stop checking the process object to avoid repeated warnings.
            process = None

        try:
            # Just try to connect to the server without making a real request
            response = requests.get(f"{url}/health", timeout=5)
            if response.status_code < 500:
                # Root path might not exist, but server is up.
                # Or, any non-server error means server is up
                logger.info(f"✅ Server at {url} is running")
                return True
            else:
                logger.error(
                    f"❌ Server at {url} returned error: {response.status_code}"
                )
                return False
        except requests.exceptions.ConnectionError:
            pass
        except Exception as e:
            logger.error(f"❌ Error connecting to {url}: {e}")
            return False
        time.sleep(poll_interval)

    logger.error(f"❌ Server at {url} failed to start after {timeout} seconds")
    return False

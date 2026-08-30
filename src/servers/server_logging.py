import uvicorn.config


def get_log_config(log_filepath: str = None):
    base_config = uvicorn.config.LOGGING_CONFIG.copy()
    log_format = "%(asctime)s | %(levelprefix)s | %(message)s"
    base_config["formatters"]["default"]["fmt"] = log_format
    if log_filepath is not None:
        base_config["handlers"]["file"] = {
            "formatter": "file",  # Use a custom formatter without colors
            "class": "logging.FileHandler",
            "filename": log_filepath,
            "mode": "a",
        }
        # Add a formatter without colors for file logging
        base_config["formatters"]["file"] = {
            "()": "uvicorn.logging.DefaultFormatter",
            "fmt": log_format,
            "use_colors": False,  # Explicitly disable colors
        }
        base_config["loggers"]["uvicorn"]["handlers"].append("file")
    return base_config

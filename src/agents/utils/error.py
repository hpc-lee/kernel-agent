class FeedbackError(Exception):
    def __init__(self, feedback: str, logging_message: str = None):
        self.feedback = feedback
        if logging_message is None:
            logging_message = self.feedback
        self.logging_message = logging_message

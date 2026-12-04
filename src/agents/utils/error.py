class FeedbackError(Exception):
    def __init__(self, feedback: str, logging_message: str = None):
        self.feedback = feedback
        if logging_message is None:
            logging_message = self.feedback
        self.logging_message = logging_message


class LintError(FeedbackError):
    """nvcc syntax/compile check failed before the full build."""


class CompileError(FeedbackError):
    """The compile service failed to build the candidate."""


class ExecutionError(FeedbackError):
    """The GPU service failed to execute the binary."""


class NumericsError(FeedbackError):
    """The binary ran but failed numerical verification."""


class ProtocolError(FeedbackError):
    """The driver output violated the BENCH_LINE / passed contract."""


class StabilityError(FeedbackError):
    """The kernel passed once but failed under 16 repeated launches."""

"""Custom exceptions for the AegisX system.

This module defines all custom exception classes used across the project to provide
more granular error handling and reporting.
"""

class AegisXError(Exception):
    """Base exception class for all custom AegisX errors."""
    pass

class ModelLoadError(AegisXError):
    """Raised when an AI model or weight file fails to load properly."""
    pass

class PreprocessingError(AegisXError):
    """Raised when an error occurs during media preprocessing or data extraction."""
    pass

class ToolExecutionError(AegisXError):
    """Raised when a forensic tool encounters a fatal error during its execution."""
    pass

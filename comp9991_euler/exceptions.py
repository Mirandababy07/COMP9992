"""
Custom exception classes for ESG report encoding.

This module defines the application-specific exceptions used across the system.
"""

from typing import Any, Optional


class ESGEncodingError(Exception):
    """Base exception class for the ESG encoding module."""

    def __init__(self, message: str, error_code: Optional[str] = None, details: Optional[Any] = None) -> None:
        """
        Initialize the exception.

        Args:
            message: Error message.
            error_code: Optional error code.
            details: Optional error details.
        """
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.details = details

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        if self.error_code:
            return f"[{self.error_code}] {self.message}"
        return self.message


class ContentExtractionError(ESGEncodingError):
    """Raised when content extraction fails."""

    def __init__(self, message: str, file_path: Optional[str] = None, page_number: Optional[int] = None) -> None:
        """
        Initialize a content extraction error.

        Args:
            message: Error message.
            file_path: File path.
            page_number: Page number.
        """
        super().__init__(message, "CONTENT_EXTRACTION_ERROR")
        self.file_path = file_path
        self.page_number = page_number

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        if self.file_path:
            base_msg += f" (file: {self.file_path}"
            if self.page_number:
                base_msg += f", page: {self.page_number}"
            base_msg += ")"
        return base_msg


class SegmentStructuringError(ESGEncodingError):
    """Raised when segment structuring fails."""

    def __init__(self, message: str, segment_id: Optional[str] = None, segment_type: Optional[str] = None) -> None:
        """
        Initialize a segment structuring error.

        Args:
            message: Error message.
            segment_id: Segment ID.
            segment_type: Segment type.
        """
        super().__init__(message, "SEGMENT_STRUCTURING_ERROR")
        self.segment_id = segment_id
        self.segment_type = segment_type

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        if self.segment_id:
            base_msg += f" (segment_id: {self.segment_id}"
            if self.segment_type:
                base_msg += f", type: {self.segment_type}"
            base_msg += ")"
        return base_msg


class ContentEmbeddingError(ESGEncodingError):
    """Raised when content embedding fails."""

    def __init__(self, message: str, model_name: Optional[str] = None, batch_size: Optional[int] = None) -> None:
        """
        Initialize a content embedding error.

        Args:
            message: Error message.
            model_name: Model name.
            batch_size: Batch size.
        """
        super().__init__(message, "CONTENT_EMBEDDING_ERROR")
        self.model_name = model_name
        self.batch_size = batch_size

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        if self.model_name:
            base_msg += f" (model: {self.model_name}"
            if self.batch_size:
                base_msg += f", batch_size: {self.batch_size}"
            base_msg += ")"
        return base_msg


class ModelLoadError(ESGEncodingError):
    """Raised when model loading fails."""

    def __init__(self, message: str, model_name: str, model_path: Optional[str] = None) -> None:
        """
        Initialize a model load error.

        Args:
            message: Error message.
            model_name: Model name.
            model_path: Model path.
        """
        super().__init__(message, "MODEL_LOAD_ERROR")
        self.model_name = model_name
        self.model_path = model_path

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        base_msg += f" (model: {self.model_name}"
        if self.model_path:
            base_msg += f", path: {self.model_path}"
        base_msg += ")"
        return base_msg


class ConfigurationError(ESGEncodingError):
    """Raised when configuration is invalid."""

    def __init__(self, message: str, config_key: Optional[str] = None, config_value: Optional[Any] = None) -> None:
        """
        Initialize a configuration error.

        Args:
            message: Error message.
            config_key: Configuration key.
            config_value: Configuration value.
        """
        super().__init__(message, "CONFIGURATION_ERROR")
        self.config_key = config_key
        self.config_value = config_value

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        if self.config_key:
            base_msg += f" (config: {self.config_key}"
            if self.config_value is not None:
                base_msg += f"={self.config_value}"
            base_msg += ")"
        return base_msg


class FileFormatError(ESGEncodingError):
    """Raised when a file format is invalid or unexpected."""

    def __init__(self, message: str, file_path: str, expected_format: Optional[str] = None) -> None:
        """
        Initialize a file format error.

        Args:
            message: Error message.
            file_path: File path.
            expected_format: Expected file format.
        """
        super().__init__(message, "FILE_FORMAT_ERROR")
        self.file_path = file_path
        self.expected_format = expected_format

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        base_msg += f" (file: {self.file_path}"
        if self.expected_format:
            base_msg += f", expected_format: {self.expected_format}"
        base_msg += ")"
        return base_msg


class ProcessingTimeoutError(ESGEncodingError):
    """Raised when processing exceeds the allowed timeout."""

    def __init__(self, message: str, timeout_seconds: Optional[float] = None, operation: Optional[str] = None) -> None:
        """
        Initialize a processing timeout error.

        Args:
            message: Error message.
            timeout_seconds: Timeout in seconds.
            operation: Operation name.
        """
        super().__init__(message, "PROCESSING_TIMEOUT_ERROR")
        self.timeout_seconds = timeout_seconds
        self.operation = operation

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        if self.operation:
            base_msg += f" (operation: {self.operation}"
            if self.timeout_seconds:
                base_msg += f", timeout: {self.timeout_seconds}s"
            base_msg += ")"
        return base_msg


class ValidationError(ESGEncodingError):
    """Raised when data validation fails."""

    def __init__(self, message: str, field_name: Optional[str] = None, invalid_value: Optional[Any] = None) -> None:
        """
        Initialize a validation error.

        Args:
            message: Error message.
            field_name: Field name.
            invalid_value: Invalid value.
        """
        super().__init__(message, "VALIDATION_ERROR")
        self.field_name = field_name
        self.invalid_value = invalid_value

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        base_msg = super().__str__()
        if self.field_name:
            base_msg += f" (field: {self.field_name}"
            if self.invalid_value is not None:
                base_msg += f", value: {self.invalid_value}"
            base_msg += ")"
        return base_msg


# Used in services for input validation issues such as duplicate email,
# missing email, incorrect password, and similar cases.
class InputError(Exception):
    """Input validation failure - HTTP 400."""

    def __init__(self, message: str) -> None:
        """
        Initialize an input error.

        Args:
            message: Error message.
        """
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        return self.message


# Used for missing auth headers, malformed tokens, invalid tokens,
# unknown users, and similar access/authentication failures.
class AccessError(Exception):
    """Permission denied / authentication failed - HTTP 403."""

    def __init__(self, message: str) -> None:
        """
        Initialize an access error.

        Args:
            message: Error message.
        """
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:
        """Return the string representation of the exception."""
        return self.message
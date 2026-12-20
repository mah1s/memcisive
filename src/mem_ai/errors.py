"""One error format for every error response:

    {"error": "<machine-readable code>", "error_description": "<human-readable text>"}

plus an optional "details" field. Codes follow OAuth 2.0 / RFC 6750 where one
applies (invalid_client, invalid_token, insufficient_scope, invalid_scope).
"""

import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg import OperationalError
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger(__name__)

# Codes for errors raised without one (e.g. FastAPI's own 404 and 405).
_DEFAULT_CODES = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_media_type",
    422: "invalid_request",
    429: "rate_limited",
    500: "server_error",
    503: "service_unavailable",
}


class ErrorResponse(BaseModel):
    error: str = Field(description="Machine-readable error code.", examples=["invalid_token"])
    error_description: str = Field(description="Human-readable explanation.")
    details: Any | None = Field(default=None, description="Extra structured information, if any.")


class APIError(HTTPException):
    """An HTTP error with an explicit error code."""

    def __init__(
        self,
        status_code: int,
        error: str,
        description: str,
        *,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=description, headers=headers)
        self.error = error
        self.details = details


def error_responses(*status_codes: int) -> dict[int | str, dict[str, Any]]:
    """OpenAPI `responses=` entries documenting ErrorResponse for these statuses."""
    return {code: {"model": ErrorResponse, "description": HTTPStatus(code).phrase} for code in status_codes}


def error_response(status_code: int, error: str, description: str, details: Any = None,
          headers: dict[str, str] | None = None) -> JSONResponse:
    body = ErrorResponse(error=error, error_description=description, details=details)
    return JSONResponse(body.model_dump(exclude_none=True), status_code=status_code, headers=headers)


async def _handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    if isinstance(exc, APIError):
        return error_response(exc.status_code, exc.error, exc.detail, exc.details, exc.headers)
    description = exc.detail if isinstance(exc.detail, str) else HTTPStatus(exc.status_code).phrase
    code = _DEFAULT_CODES.get(exc.status_code, "error")
    return error_response(exc.status_code, code, description, headers=exc.headers)


async def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    # Location, message and type only: never echo the submitted input back.
    details = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return error_response(422, "invalid_request", "The request body or parameters are invalid.", details)


async def _handle_database_unavailable(request: Request, exc: Exception) -> JSONResponse:
    # Connection refused, database restarting, or no free pooled connection in time.
    logger.error("Database unavailable on %s %s: %s", request.method, request.url.path, exc)
    return error_response(503, "service_unavailable", "The service is temporarily unavailable.",
                 headers={"Retry-After": "5"})


async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return error_response(500, "server_error", "Internal server error.")


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(StarletteHTTPException, _handle_http_exception)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(OperationalError, _handle_database_unavailable)
    app.add_exception_handler(PoolTimeout, _handle_database_unavailable)
    app.add_exception_handler(Exception, _handle_unexpected_error)

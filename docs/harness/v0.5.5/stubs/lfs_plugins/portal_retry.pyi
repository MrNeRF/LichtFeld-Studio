from contextlib import contextmanager
from contextvars import ContextVar
from datetime import timezone
from email.utils import parsedate_to_datetime
from http.client import RemoteDisconnected
import math
import errno
import random
import socket
import time
import urllib.error

def retry_after(headers):
    ...

@contextmanager
def transfer_attempts(callback, cancel):
    ...

def is_transient(exc):
    ...

def retry_call(operation, *, idempotent, attempts=4, sleep=None):
    ...
